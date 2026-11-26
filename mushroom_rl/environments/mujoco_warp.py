from contextlib import contextmanager
from types import SimpleNamespace

import mujoco
import mujoco_warp as mj_warp
import torch

import warp as wp

from mushroom_rl.core import VectorizedEnvironment, MDPInfo
from mushroom_rl.core.spaces import Box
from mushroom_rl.utils.mujoco import WarpObservationHelper, MujocoViewer
from mushroom_rl.utils.torch_utils import TorchUtils
from mushroom_rl.environments.mujoco import MuJoCo


class MuJoCoWarp(VectorizedEnvironment):
    """
    Class to create N parallel environments using MuJoCo Warp for GPU-accelerated batch simulation.

    Simulation on GPU is not bit-reproducible across runs with the same seed. Construct the environment with
    ``device='cpu'`` for bit-reproducible results.

    With ``use_graph_capture`` on a CUDA device, the whole of ``step_all`` (the hooks, the Warp physics and the torch
    code that builds the observation, the reward and the info) is recorded once as one torch CUDA graph, and every
    later step is a replay of it. So is the whole of ``reset_all``: the reset of the simulation, ``setup`` with the
    forward pass it runs, and the observation. Recording runs the Python code once, so the step and the setup of a
    subclass must:

    - read nothing back to the host: no ``.item()``, ``bool(tensor)``, ``nonzero``, indexing with a boolean mask,
      ``torch.where`` with one argument, and no tensor built from Python data (``torch.tensor([...])``);
    - update in place the tensors they keep from one call to the next (``x.copy_(y)``, ``x[...] = y``): an attribute
      that is reassigned stays, in the graph, the tensor it held when the graph was recorded;
    - act on every world, the selected ones through the mask (``torch.where(env_mask, new, old)``);
    - return from ``_capture_key`` every Python value they read that can change after construction: the graphs are
      recorded again whenever the key changes.

    A subclass that does not follow these rules sets ``capture_step = False`` or ``capture_reset = False``: only the
    physics, or the reset of the simulation, is then recorded, by Warp alone.

    The constraint solver stops as soon as every world has converged, through a conditional node Warp inserts in
    the graph. ``capture_early_exit = False`` leaves it out of the graphs recorded with torch: the solver then runs
    its full number of iterations at every solve, with the same results, as every world stops its updates once
    converged. That costs little with a handful of iterations and far too much with MuJoCo's default of 100.

    """

    capture_step = True
    capture_reset = True
    capture_early_exit = True

    # Calls run eagerly, on the stream the graphs are recorded on, before the first recording: they initialize what
    # torch and Warp create lazily (cuBLAS workspaces, kernel modules), which cannot happen during a recording.
    _capture_warmup_steps = 3

    def __init__(self, xml_file, actuation_spec, observation_spec, gamma, horizon, num_envs, timestep=None,
                 n_substeps=1, n_intermediate_steps=1, additional_data_spec=None, collision_groups=None,
                 max_joint_vel=None, nconmax=None, njmax=None, use_graph_capture=False, device=None,
                 warp_log_level=wp.LOG_WARNING, **viewer_params):
        """
        Constructor.

        Args:
            xml_file (str/xml handle): A string with a path to the xml or an Mujoco xml handle.
            actuation_spec (list): A list specifying the names of the joints which should be controllable by the
               agent. Can be left empty when all actuators should be used;
            observation_spec (list): A list containing the names of data that should be made available to the agent
               as an observation and their type (ObservationType). They are combined with a key, which is used to
               access the data. An entry in the list is given by: (key, name, type). The name can later be used to
               retrieve specific observations;
            gamma (float): The discounting factor of the environment;
            horizon (int): The maximum horizon for the environment;
            num_envs (int): The number of parallel worlds to simulate;
            timestep (float): The timestep used by the MuJoCo simulator. If None, the default timestep specified in
               the XML will be used;
            n_substeps (int, 1): The number of substeps to use by the MuJoCo simulator. An action given by the agent
               will be applied for n_substeps before the agent receives the next observation and can act accordingly;
            n_intermediate_steps (int, 1): The number of steps between every action taken by the agent. Similar to
               n_substeps but allows the user to modify, control and access intermediate states.
            additional_data_spec (list, None): A list containing the data fields of interest, which should be read
               from or written to during simulation. The entries are given as the following tuples: (key, name,
               type) key is a string for later referencing in the "_read_data" and "_write_data" methods. The name
               is the name of the object in the XML specification and the type is the ObservationType;
            collision_groups (list, None): A list containing groups of geoms for which collisions should be checked
               during simulation via ``_check_collision``. The entries are given as: ``(key, geom_names)``, where
               key is a string for later referencing in the "_check_collision" method, and geom_names is a list of
               geom names in the XML specification.
            max_joint_vel (list, None): A list with the maximum joint velocities which are provided in the mdp_info.
               The list has to define a maximum velocity for every occurrence of JOINT_VEL in the observation_spec.
               The velocity will not be limited in mujoco;
            nconmax (int, None): Number of contacts to allocate per world. If None, mujoco_warp picks a default
               based on the model;
            njmax (int, None): Number of constraints to allocate per world. If None, mujoco_warp picks a default
               based on the model;
            use_graph_capture (bool, False): Whether to run the step and the reset of the simulation as captured
               CUDA graphs instead of launching every kernel individually. On a CUDA device the whole step is
               recorded with torch, see the class documentation; otherwise, or with ``capture_step = False``, the
               physics alone is recorded with Warp;
            device (str, None): the device the simulation data and every tensor returned by the environment live
               on. If None, the default torch device is used;
            warp_log_level (int, wp.LOG_WARNING): the process-wide Warp log level (``wp.config.log_level``) set on
               construction. Pass ``wp.LOG_INFO`` to print Warp's initialization banner and module-load messages;
            **viewer_params: other parameters to be passed to the viewer.
               See MujocoViewer documentation for the available options.

        """
        self._mj_warp = mj_warp
        self._wp = wp

        wp.config.log_level = warp_log_level
        wp.init()
        device = TorchUtils.get_device(device)
        wp.set_device(wp.device_from_torch(device))

        self._model = MuJoCo.load_model(xml_file)
        if timestep is not None:
            self._model.opt.timestep = timestep
            self._timestep = timestep
        else:
            self._timestep = self._model.opt.timestep

        self._num_envs = num_envs
        self._n_intermediate_steps = n_intermediate_steps
        self._n_substeps = n_substeps
        self._viewer_params = viewer_params
        self._viewer = None
        self._obs = None

        self._use_graph_capture = use_graph_capture

        self._sim_step_graph = None

        # The step and the reset recorded with torch, and what recording them needs, made on the first call.
        self._cuda = torch.device(device).type == "cuda"
        self._graphs = {}
        self._capture_stream = None
        self._capture_stream_wp = None
        self._capture_warmup_left = dict(step=self._capture_warmup_steps, reset=self._capture_warmup_steps)
        self.n_step_captures = 0
        self.n_reset_captures = 0

        self._model_wp = mj_warp.put_model(self._model)
        self._data_wp = mj_warp.make_data(
            self._model, nworld=num_envs, nconmax=nconmax, njmax=njmax
        )

        self._reset_mask_t = torch.zeros(
            self._num_envs, dtype=torch.bool, device=device
        )
        self._reset_mask_wp = wp.from_torch(self._reset_mask_t)

        self._reset_graph = None

        _tmp_data = mujoco.MjData(self._model)
        self._action_indices = MuJoCo.get_action_indices(
            self._model, _tmp_data, actuation_spec
        )
        action_space = MuJoCo.get_action_space(self._action_indices, self._model)

        self.obs_helper = WarpObservationHelper(
            observation_spec,
            self._model,
            self._data_wp,
            max_joint_velocity=max_joint_vel,
        )
        observation_space = Box(*self.obs_helper.get_obs_limits())

        self.additional_data = {}
        if additional_data_spec is not None:
            for key, name, ot in additional_data_spec:
                self.additional_data[key] = (name, ot)

        self.collision_groups = {}
        if collision_groups is not None:
            for name, geom_names in collision_groups:
                col_group = []
                for geom_name in geom_names:
                    mj_id = mujoco.mj_name2id(
                        self._model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
                    )
                    assert (
                        mj_id != -1
                    ), f'geom "{geom_name}" not found! Can\'t be used for collision-checking.'
                    col_group.append(mj_id)
                self.collision_groups[name] = set(col_group)

        self._collision_masks = dict()
        for name, ids in self.collision_groups.items():
            mask = torch.zeros(self._model.ngeom, dtype=torch.bool, device=device)
            mask[list(ids)] = True
            self._collision_masks[name] = mask
        self._contact_slots = torch.arange(self._data_wp.naconmax, dtype=torch.int32, device=device)

        mdp_info = MDPInfo(
            observation_space,
            action_space,
            gamma,
            horizon,
            self.dt,
            backend="torch",
            device=device,
        )
        mdp_info = self._modify_mdp_info(mdp_info)

        mujoco.set_mju_user_warning(MuJoCo.user_warning_raise_exception)

        self._recompute_action_per_step = (
            type(self)._compute_action != MuJoCoWarp._compute_action
        )

        self._action_indices_t = torch.as_tensor(
            self._action_indices, device=device, dtype=torch.long
        )

        super().__init__(mdp_info, num_envs)

    # ------------------------------------------------------------------
    # VectorizedEnvironment interface
    # ------------------------------------------------------------------

    def step_all(self, env_mask, action):
        if not self._capturing_step():
            return self._step(env_mask, action)

        action = torch.as_tensor(action, device=self.info.device)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        if action.shape[0] != self._num_envs or tuple(env_mask.shape) != (self._num_envs,):
            return self._step(env_mask, action)

        return self._replay("step", self._step, env_mask, action)

    def _step(self, env_mask, action):
        """
        One step of every world: the body of ``step_all``, and what the CUDA graph records.

        """
        action = self._preprocess_action(action)
        if isinstance(action, torch.Tensor) and action.dim() == 1:
            action = action.unsqueeze(0)
        self._step_init(self._obs, action)

        ctrl_action = None

        for i in range(self._n_intermediate_steps):
            if self._recompute_action_per_step or ctrl_action is None:
                ctrl_action = self._compute_action(self._obs, action)
                self._set_ctrl(ctrl_action, env_mask)

            self._simulation_pre_step()

            self._step_simulation()

            self._simulation_post_step()

        cur_obs = self._create_observation(self.obs_helper.build_obs())

        self._step_finalize()

        absorbing = self.is_absorbing(cur_obs)
        reward = self.reward(self._obs, action, cur_obs, absorbing)
        info = self._create_info_dictionary(cur_obs)

        if self._obs is None:
            self._obs = cur_obs.clone()
        else:
            self._obs.copy_(cur_obs)

        return self._modify_observation(cur_obs), reward, absorbing & env_mask, info

    # ------------------------------------------------------------------
    # Recording the step and the reset as torch CUDA graphs
    # ------------------------------------------------------------------

    def _capturing_step(self):
        """
        Returns:
            Whether the whole step runs as a torch CUDA graph.

        """
        return self._use_graph_capture and self.capture_step and self._cuda

    def _capturing_reset(self):
        """
        Returns:
            Whether the whole reset runs as a torch CUDA graph.

        """
        return self._use_graph_capture and self.capture_reset and self._cuda

    def _replay(self, name, body, *inputs):
        """
        Run the step or the reset as a torch CUDA graph: eagerly while warming up, then recorded once and replayed.
        The graph is recorded again when the capture key or the shape of an input changes.

        Args:
            name (str): ``"step"`` or ``"reset"``;
            body (callable): ``_step`` or ``_reset``;
            *inputs (torch.Tensor): the arguments of the body, copied into the input buffers of the graph.

        Returns:
            What the body returns, as tensors of their own.

        """
        key = self._capture_key()
        graph = self._graphs.get(name)
        if graph is not None and (key != graph.key or any(value.shape != buffer.shape or value.dtype != buffer.dtype
                                                          for value, buffer in zip(inputs, graph.inputs))):
            self._release_graph(name)
            self._capture_warmup_left[name] = max(self._capture_warmup_left[name], 1)

        if name not in self._graphs:
            self._prepare_capture()
            if self._capture_warmup_left[name] > 0:
                self._capture_warmup_left[name] -= 1
                with torch.no_grad(), self._on_capture_stream():
                    return body(*inputs)
            self._record(name, body, inputs, key)

        graph = self._graphs[name]
        with torch.no_grad():
            for buffer, value in zip(graph.inputs, inputs):
                buffer.copy_(value)
            graph.torch_graph.replay()

            # The outputs of the graph are overwritten by the next replay, and the dataset keeps what it is given.
            return self._cloned(graph.outputs)

    @staticmethod
    def _cloned(outputs):
        if isinstance(outputs, torch.Tensor):
            return outputs.clone()
        if isinstance(outputs, dict):
            return {k: MuJoCoWarp._cloned(v) for k, v in outputs.items()}
        if isinstance(outputs, tuple):
            return tuple(MuJoCoWarp._cloned(v) for v in outputs)
        return outputs

    def _prepare_capture(self):
        """
        Create the stream the graphs are recorded on, shared by torch and Warp, which the default stream of either
        cannot be, and set whether the solver keeps its early exit (see ``capture_early_exit``).

        """
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.info.device)
            self._capture_stream_wp = wp.stream_from_torch(self._capture_stream)
        self._model_wp.opt.graph_conditional = bool(self.capture_early_exit)

    @contextmanager
    def _on_capture_stream(self):
        """
        Run torch and Warp on the capture stream, ordered after and before the work of their current streams.

        """
        stream = self._capture_stream
        current = torch.cuda.current_stream(stream.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream), wp.ScopedStream(self._capture_stream_wp, sync_enter=True, sync_exit=True):
            yield
        current.wait_stream(stream)

    def _record(self, name, body, inputs, key):
        """
        Record the step or the reset as a torch CUDA graph, its Warp kernels included. Recording executes nothing:
        the body runs at the replay that follows.

        Args:
            name (str): ``"step"`` or ``"reset"``;
            body (callable): ``_step`` or ``_reset``;
            inputs (tuple): the arguments of this call, copied into the input buffers of the graph;
            key: the value of ``_capture_key`` the graph is recorded for.

        """
        graph = SimpleNamespace(key=key, inputs=[value.clone() for value in inputs],
                                torch_graph=torch.cuda.CUDAGraph())
        stream_wp = self._capture_stream_wp
        try:
            with torch.no_grad(), wp.ScopedStream(stream_wp, sync_enter=True):
                # Warp pauses and resumes the recording around the early exit of the solver, in the mode it takes
                # the recording to have been started with: thread local, unless told otherwise.
                with torch.cuda.graph(graph.torch_graph, stream=self._capture_stream,
                                      capture_error_mode="thread_local"):
                    # Tell Warp the stream is being recorded, so it records its kernels and allocations into the
                    # graph.
                    wp.capture_begin(stream=stream_wp, external=True, force_module_load=False)
                    try:
                        graph.outputs = body(*graph.inputs)
                    finally:
                        # Keeps the Warp modules the graph launches loaded.
                        graph.warp_graph = wp.capture_end(stream=stream_wp)
        except Exception as error:
            hint = "capture_early_exit = False, or " if self.capture_early_exit else ""
            raise RuntimeError(
                f"recording the {name} of {type(self).__name__} as a CUDA graph failed. To run without it, set "
                f"{hint}capture_{name} = False on the class, or use_graph_capture=False."
            ) from error

        self._graphs[name] = graph
        count = getattr(self, f"n_{name}_captures") + 1
        setattr(self, f"n_{name}_captures", count)
        print(f"[MuJoCoWarp] {type(self).__name__}: {name} recorded as a CUDA graph (recording {count})", flush=True)

    def _release_graph(self, name):
        """
        Drop the recorded step or reset, so the next call records it again.

        """
        graph = self._graphs.pop(name, None)
        if graph is not None:
            torch.cuda.synchronize(self.info.device)
            graph.torch_graph.reset()

    def _step_simulation(self):
        """
        Advance the simulation of every world by ``n_substeps`` simulation steps. When ``use_graph_capture`` is True
        and the whole step is not recorded with torch, this is the sequence of steps captured as a CUDA graph by
        Warp: the graph is captured on the first call and replayed on every call.

        """
        if self._use_graph_capture and not self._capturing_step():
            if self._sim_step_graph is None:
                with self._wp.ScopedCapture() as cap:
                    for _ in range(self._n_substeps):
                        self._mj_warp.step(self._model_wp, self._data_wp)
                self._sim_step_graph = cap.graph

            self._wp.capture_launch(self._sim_step_graph)
        else:
            for _ in range(self._n_substeps):
                self._mj_warp.step(self._model_wp, self._data_wp)

    def reset_all(self, env_mask, state=None):
        if state is not None or not self._capturing_reset() or tuple(env_mask.shape) != (self._num_envs,):
            return self._reset(env_mask, state)

        return self._replay("reset", self._reset, env_mask)

    def _reset(self, env_mask, state=None):
        """
        One reset of the selected worlds: the body of ``reset_all``, and what the CUDA graph records.

        """
        self._reset_mask_t.copy_(env_mask)
        self._reset_simulation(self._reset_mask_wp)
        self.setup(env_mask, state)

        obs = self._create_observation(self.obs_helper.build_obs())
        obs = self._modify_observation(obs)

        if self._obs is None:
            self._obs = obs.clone()
        else:
            self._obs.copy_(torch.where(env_mask.view(-1, *([1] * (obs.dim() - 1))), obs, self._obs))

        info = self._create_info_dictionary(obs)
        return obs.clone(), info

    def _reset_simulation(self, reset_mask_wp):
        """
        Reset the simulation data of the selected worlds. When ``use_graph_capture`` is True and the whole reset is
        not recorded with torch, this is the reset captured as a CUDA graph by Warp: the graph is captured on the
        first call and replayed on every call, reading the mask array passed on the first call, so every later call
        must pass that same array, with its contents updated.

        Args:
            reset_mask_wp (warp.array): boolean array of shape (num_envs,) selecting the worlds to reset.

        """
        if self._use_graph_capture and not self._capturing_reset():
            if self._reset_graph is None:
                with self._wp.ScopedCapture() as cap:
                    self._mj_warp.reset_data(self._model_wp, self._data_wp, reset=reset_mask_wp)
                self._reset_graph = cap.graph

            self._wp.capture_launch(self._reset_graph)
        else:
            self._mj_warp.reset_data(self._model_wp, self._data_wp, reset=reset_mask_wp)

    def render_all(self, env_mask, record=False):
        if self._viewer is None:
            self._viewer = MujocoViewer(
                self._model, self.dt, record=record, **self._viewer_params
            )

        render_data = mujoco.MjData(self._model)
        self._mj_warp.get_data_into(
            render_data, self._model, self._data_wp, world_id=self._default_env
        )

        return self._viewer.render(render_data, record)

    def stop(self):
        if self._viewer is not None:
            self._viewer.stop()
            del self._viewer
            self._viewer = None

    def seed(self, seed):

        torch.manual_seed(seed)

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    def reward(self, obs, action, next_obs, absorbing):
        """
        Compute the reward based on the given transition, for every world.

        Args:
            obs (torch.Tensor): the current observation, shape (num_envs, obs_dim);
            action (torch.Tensor): the action applied in the current observation, shape (num_envs, action_dim);
            next_obs (torch.Tensor): the observation reached after applying the given action, shape
                (num_envs, obs_dim);
            absorbing (torch.Tensor): boolean tensor of shape (num_envs,) indicating, for each world, whether
                next_obs is an absorbing state or not.

        Returns:
            The reward for every world, as a torch.Tensor of shape (num_envs,).

        """
        raise NotImplementedError

    def is_absorbing(self, obs):
        """
        Check, for every world, whether the given observation is an absorbing state or not.

        Args:
            obs (torch.Tensor): the observation of every world, shape (num_envs, obs_dim).

        Returns:
            A boolean torch.Tensor of shape (num_envs,) indicating, for each world, whether that observation is
            absorbing or not.

        """
        raise NotImplementedError

    def setup(self, env_mask, obs):
        """
        Execute setup code after a reset, for the selected worlds. With ``use_graph_capture`` this code is recorded
        as part of the reset, so it follows the rules of the step: it updates every world through the mask, in place,
        and reads nothing back to the host.

        Args:
            env_mask (torch.Tensor): boolean mask of shape (num_envs,) selecting the worlds being reset;
            obs (torch.Tensor, None): observations of every world, shape (num_envs, obs_dim), or None.

        """
        if obs is not None:
            self.obs_helper.modify_data(obs, torch.where(env_mask)[0])

    # ------------------------------------------------------------------
    # Overridable hooks
    # ------------------------------------------------------------------

    def _modify_mdp_info(self, mdp_info):
        """
        This method can be overridden to modify the automatically generated MDPInfo data structure.
        By default, returns the given mdp_info structure unchanged.

        Args:
            mdp_info (MDPInfo): the MDPInfo structure automatically computed by the environment.

        Returns:
            The modified MDPInfo data structure.

        """
        return mdp_info

    def _create_observation(self, obs):
        """
        This method can be overridden to create a custom observation. Should be used to append observations which
        have been registered via obs_helper.add_obs(self, name, o_type, length, min_value, max_value).

        Args:
            obs (torch.Tensor): the generated observation, shape (num_envs, obs_dim).

        Returns:
            The environment observation.

        """
        return obs

    def _modify_observation(self, obs):
        """
        This method can be overridden to edit the created observation. This is done after the reward and absorbing
        functions are evaluated. Especially useful to transform the observation into different frames. If the
        original observation order is not preserved, the helper functions in ObservationHelper break.

        Args:
            obs (torch.Tensor): the generated observation, shape (num_envs, obs_dim).

        Returns:
            The environment observation.

        """
        return obs

    def _create_info_dictionary(self, obs):
        """
        This method can be overridden to create a custom info dictionary.

        Args:
            obs (torch.Tensor): the generated observation, shape (num_envs, obs_dim).

        Returns:
            The information dictionary.

        """
        return {}

    def _preprocess_action(self, action):
        """
        Compute a transformation of the action provided to the environment.

        Args:
            action (torch.Tensor): the actions provided to the environment, shape (num_envs, action_dim).

        Returns:
            The action to be used for the current step.

        """
        return action

    def _compute_action(self, obs, action):
        """
        Compute a transformation of the action at every intermediate step.

        Args:
            obs (torch.Tensor): the current observation of every world;
            action (torch.Tensor): the action provided at every step.

        Returns:
            The action to be set as the simulation control signal.

        """
        return action

    def _step_init(self, obs, action):
        """
        Allows information to be initialized at the start of a step.

        """
        pass

    def _capture_key(self):
        """
        This method can be overridden to return the Python values the step reads that can change after construction
        (weights, ranges, switches), as one hashable value. With the step recorded as a CUDA graph, the graph holds
        the values it was recorded with, and is recorded again whenever this changes. Nothing by default.

        Returns:
            A hashable value.

        """
        return ()

    def _simulation_pre_step(self):
        """
        Allows information to be accessed and changed at every intermediate step before taking a step in the
        mujoco_warp simulation.

        """
        pass

    def _simulation_post_step(self):
        """
        Allows information to be accessed at every intermediate step after taking a step in the mujoco_warp
        simulation.

        """
        pass

    def _step_finalize(self):
        """
        Allows information to be accessed at the end of a step.

        """
        pass

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _set_ctrl(self, ctrl_action, env_mask):
        """
        Write ctrl_action into the warp data for active environments. Inactive environments (env_mask=False) keep
        their previous control signal.

        Args:
            ctrl_action (torch.Tensor): the control signal for every world, shape (num_envs, len(actuation_spec));
            env_mask (torch.Tensor): boolean tensor of shape (num_envs,) selecting the worlds to write to.

        """
        ctrl = wp.to_torch(self._data_wp.ctrl)

        ctrl_action_t = (
            ctrl_action
            if isinstance(ctrl_action, torch.Tensor)
            else torch.as_tensor(ctrl_action, device=self.info.device, dtype=ctrl.dtype)
        )
        ctrl_action_t = ctrl_action_t.to(ctrl.dtype)

        columns = self._action_indices_t
        ctrl[:, columns] = torch.where(env_mask.unsqueeze(1), ctrl_action_t, ctrl[:, columns])

    def _read_data(self, name, env_indices=None):
        """
        Read data from the mujoco_warp data structure.

        Args:
            name (string): A name referring to an entry contained in the additional_data_spec list handed to the
                constructor;
            env_indices (torch.Tensor, None): indices of the worlds to read; if None, all worlds are returned.

        Returns:
            The desired data as a torch.Tensor, shape (len(env_indices) or num_envs, ...).

        """
        field_name, ot = self.additional_data[name]

        return self.obs_helper.get_state(field_name, ot, env_indices)

    def _write_data(self, name, value, env_indices=None):
        """
        Write data to the mujoco_warp data structure. Only JOINT_POS and JOINT_VEL entries are supported.

        Args:
            name (string): A name referring to an entry contained in the additional_data_spec list handed to the
                constructor;
            value (torch.Tensor): The data to write, shape (len(env_indices) or num_envs, ...);
            env_indices (torch.Tensor, None): indices of the worlds to write to; if None, all worlds are written.

        """
        field_name, ot = self.additional_data[name]

        self.obs_helper.set_state(field_name, ot, value, env_indices)

    # ------------------------------------------------------------------
    # Collision helpers
    # ------------------------------------------------------------------

    def _check_collision(self, group1, group2):
        """
        Check, for every world, whether a collision occurred between the specified groups.

        Args:
            group1 (string): A name referring to an entry contained in the collision_groups list handed to the
                constructor;
            group2 (string): A name referring to an entry contained in the collision_groups list handed to the
                constructor.

        Returns:
            A boolean torch.Tensor of shape (num_envs,) indicating, for each world, whether a collision occurred
            between the given groups or not.

        """
        match, worldid = self._match_contacts(group1, group2)

        n_matches = torch.zeros(self._num_envs, dtype=torch.int32, device=self.info.device)
        n_matches.scatter_add_(0, worldid, match.int())

        return n_matches > 0

    def _get_collision_force(self, group1, group2):
        """
        Return the collision force and torques between the specified groups, for every world. The groups are assumed
        to touch in at most one contact per world: with several contacts, the force of the first one found is
        returned.

        Args:
            group1 (string): A name referring to an entry contained in the collision_groups list handed to the
                constructor;
            group2 (string): A name referring to an entry contained in the collision_groups list handed to the
                constructor.

        Returns:
            A torch.Tensor of shape (num_envs, 6) specifying, for every world, the forces/torques [3D force + 3D
            torque] of the contact between the given groups, in the contact frame. Zero vector for worlds with no
            contact between the groups.
            http://mujoco.org/book/programming.html#siContact

        """
        match, worldid = self._match_contacts(group1, group2)

        no_contact = torch.iinfo(torch.int32).max
        contact_ids = torch.where(match, self._contact_slots, no_contact)
        first = torch.full((self._num_envs,), no_contact, dtype=torch.int32, device=self.info.device)
        first.scatter_reduce_(0, worldid, contact_ids, reduce='amin')

        force = torch.zeros((self._num_envs, 6), dtype=torch.float32, device=self.info.device)
        mj_warp.contact_force(self._model_wp, self._data_wp, wp.from_torch(first), False,
                              wp.from_torch(force, dtype=wp.spatial_vector))

        return force

    def _match_contacts(self, group1, group2):
        """
        Find the contacts between the specified groups.

        Args:
            group1 (string): A name referring to an entry contained in the collision_groups list handed to the
                constructor;
            group2 (string): A name referring to an entry contained in the collision_groups list handed to the
                constructor.

        Returns:
            A boolean torch.Tensor over the slots of the contact buffer, True for the contacts between the given
            groups, and a torch.Tensor with the world index of every slot.

        """
        mask1 = self._collision_masks[group1]
        mask2 = self._collision_masks[group2]

        geom = wp.to_torch(self._data_wp.contact.geom).long()
        g1 = geom[:, 0]
        g2 = geom[:, 1]
        is_contact = self._contact_slots < wp.to_torch(self._data_wp.nacon)
        in_solver = wp.to_torch(self._data_wp.contact.efc_address)[:, 0] >= 0
        is_flex = (g1 < 0) | (g2 < 0)
        match = is_contact & in_solver & ~is_flex & ((mask1[g1] & mask2[g2]) | (mask1[g2] & mask2[g1]))

        return match, wp.to_torch(self._data_wp.contact.worldid).long()

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------

    def get_all_observation_keys(self):
        """
        Returns:
            The list of observation keys defined in the observation specification.

        """
        return self.obs_helper.get_all_observation_keys()

    @property
    def dt(self):
        """
        Returns:
            The duration of a control step of the environment.

        """
        return self._timestep * self._n_intermediate_steps * self._n_substeps
