"""
Checks of the Go2 step recorded as a torch CUDA graph (use_graph_capture=True).

    python examples/environments/mujoco_warp/go2_graph_check.py                # everything the device allows
    python examples/environments/mujoco_warp/go2_graph_check.py --only audit --device cpu
    python examples/environments/mujoco_warp/go2_graph_check.py --only time --n-envs 4096

audit    runs a few eager steps with every part of the step switched on and reports what a recording cannot hold:
         reads back to the host (.item(), bool(tensor), nonzero, boolean-mask indexing), tensors built from Python
         data, and state the step reassigns instead of updating in place. Any device.
compare  steps an eager and a recorded environment with the same actions, randomness that differs between the two
         switched off, and prints how far apart they drift, next to two eager environments (the GPU simulation is
         not bit-reproducible). CUDA only.
time     milliseconds per step: eager, physics recorded by Warp (what use_graph_capture did before) and the whole
         step recorded by torch, with and without the resets of the fallen worlds a training run does. CUDA only.

"""

import argparse
import time
import traceback
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mushroom_rl.environments.mujoco_warp_envs import Go2Walk
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.go2.params import OPTIONAL_REWARD_TERMS
from mushroom_rl.utils.torch_utils import TorchUtils

aten = torch.ops.aten
REPO = str(Path(__file__).resolve().parents[3])

HOST_READS = {aten.nonzero, aten._local_scalar_dense, aten.is_nonzero, aten.masked_select, aten.equal,
              aten._unique2, aten.unique_dim, aten.unique_consecutive}
INDEXING = {aten.index, aten.index_put, aten.index_put_, aten._index_put_impl_}
FROM_PYTHON = {aten.lift_fresh, aten.lift_fresh_copy}


def where_in_repo():
    for frame in reversed(traceback.extract_stack()):
        if frame.filename.startswith(REPO) and not frame.filename.endswith("go2_graph_check.py"):
            return f"{frame.filename[len(REPO) + 1:]}:{frame.lineno}  {frame.line}"
    return "?"


def wraps_warp_array():
    """wp.to_torch wraps the memory of a Warp array, which copies nothing."""
    return any(f.name == "to_torch" and "warp" in f.filename for f in traceback.extract_stack())


class Audit(TorchDispatchMode):
    """Records the torch calls a CUDA graph recording cannot hold, with where in the repository they come from."""

    def __init__(self):
        super().__init__()
        self.found = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        packet = func.overloadpacket
        reason = None
        if packet in HOST_READS:
            reason = f"reads back to the host ({packet.__name__})"
        elif packet is aten.repeat_interleave and func is aten.repeat_interleave.Tensor:
            reason = "reads back to the host (repeat_interleave with tensor repeats)"
        elif packet in INDEXING:
            indices = args[1] if len(args) > 1 else kwargs.get("indices", ())
            if any(isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8) for i in indices or ()):
                reason = "indexes with a boolean mask (reads back to the host)"
        elif packet in FROM_PYTHON and not wraps_warp_array():
            reason = "builds a tensor from Python data (copies from the host)"
        elif packet in (aten._to_copy, aten.copy_):
            src = args[1] if packet is aten.copy_ else args[0]
            dst_device = args[0].device if packet is aten.copy_ else kwargs.get("device", src.device)
            if isinstance(src, torch.Tensor) and src.device.type == "cpu" and torch.device(dst_device).type == "cuda":
                reason = "copies from the host"
        if reason is not None:
            self.found.setdefault((reason, where_in_repo()), 0)
            self.found[(reason, where_in_repo())] += 1
        return func(*args, **kwargs)


def state_of(obj, prefix="", out=None, seen=None):
    """Identity of every tensor and value of every Python number held by the environment and its helpers."""
    out = {} if out is None else out
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    for name, value in vars(obj).items():
        key = prefix + name
        if isinstance(value, torch.Tensor):
            out[key] = ("tensor", id(value))
        elif isinstance(value, dict):
            out[key] = ("dict", id(value))
            for k, v in value.items():
                if isinstance(v, torch.Tensor):
                    out[f"{key}[{k}]"] = ("tensor", id(v))
        elif isinstance(value, (bool, int, float)):
            out[key] = ("number", value)
        elif type(value).__module__.startswith("mushroom_rl") and hasattr(value, "__dict__"):
            state_of(value, key + ".", out, seen)
    return out


def changed_state(before, after, exempt):
    changed = []
    for key, value in after.items():
        if key.split(".")[-1].split("[")[0] in exempt or key.startswith(("_step_graph", "_capture")):
            continue
        if key in before and before[key] != value:
            changed.append(f"{key} ({value[0]} {'reassigned' if value[0] != 'number' else 'changed'})")
    return changed


def build(args, capture, **overrides):
    kwargs = dict(num_envs=args.n_envs, use_graph_capture=capture)
    kwargs.update(overrides)
    return Go2Walk(**kwargs)


def audit(args):
    # Every part of the step on: randomization with pushes on a timer and a delay redrawn every step, every
    # optional reward term, observation noise, commands resampled on a timer, standing, slow and turning envs.
    from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.commands import UniformVelocityCommands
    commands = UniformVelocityCommands(command_resampling_time_range=(0.05, 0.1), rel_heading_envs=0.5,
                                       rel_standing_envs=0.2, frac_rotating_envs=0.2, frac_low_speed_envs=0.2)
    env = build(args, False, obs_noise=True, command_generator=commands,
                reward_weights={k: 1e-3 for k in OPTIONAL_REWARD_TERMS},
                randomization_params=dict(push_probability=0.5, mixed_chance=0.5))
    mask = torch.ones(args.n_envs, dtype=torch.bool, device=env._device)
    env.reset_all(mask)
    action = torch.zeros(args.n_envs, env.info.action_space.shape[0], device=env._device)
    env.step_all(mask, action)

    exempt = ("_reward_info", "_contacts_now")
    problems = []
    for interval in (None, (0.04, 0.08)):
        env.randomizer.params["push_interval_range"] = interval
        before = state_of(env)
        with Audit() as recorder:
            for _ in range(3):
                env.step_all(mask, action)
        problems += changed_state(before, state_of(env), exempt)
        for (reason, where), count in sorted(recorder.found.items()):
            problems.append(f"{reason}: {where}  (x{count})")
    env.stop()

    print("audit:", "nothing found" if not problems else f"{len(problems)} problems")
    for line in dict.fromkeys(problems):
        print("   ", line)
    return not problems


def fixed_commands(env, seed):
    """Every world gets its own constant command, never resampled, never standing."""
    gen = torch.Generator().manual_seed(seed)
    g = env.command_generator
    g._commands[:, :3] = (torch.rand(env._num_envs, 3, generator=gen) * 2 - 1).to(env._device)
    g._is_heading_env[:] = False
    g._is_standing_env[:] = False
    g._environments_to_resample = lambda env_mask: torch.zeros_like(env_mask)


def compare(args):
    dr = dict(push_probability=0.0, mixed_chance=0.0)
    envs = {}
    for name, capture in (("recorded", True), ("eager", False), ("eager 2", False)):
        torch.manual_seed(args.seed)
        env = build(args, capture, obs_noise=False, randomization_params=dr)
        env._model_wp.opt.graph_conditional = False  # as recorded, so the solver runs the same iterations
        mask = torch.ones(args.n_envs, dtype=torch.bool, device=env._device)
        torch.manual_seed(args.seed + 1)
        env.reset_all(mask)
        fixed_commands(env, args.seed)
        envs[name] = (env, mask)

    gen = torch.Generator().manual_seed(args.seed + 2)
    n_act = envs["eager"][0].info.action_space.shape[0]
    rows = []
    for step in range(1, args.compare_steps + 1):
        action = (0.5 * torch.randn(args.n_envs, n_act, generator=gen)).to(envs["eager"][0]._device)
        out = {name: env.step_all(mask, action) for name, (env, mask) in envs.items()}
        if step in (1, 2, 3, 4, 5, 10, 20, 50, 100, 200) or step == args.compare_steps:
            row = [step]
            for other in ("recorded", "eager 2"):
                obs_d = (out[other][0] - out["eager"][0]).abs().max().item()
                rew_d = (out[other][1] - out["eager"][1]).abs().max().item()
                info_d = max((out[other][3][k] - out["eager"][3][k]).abs().max().item() for k in out["eager"][3])
                row += [obs_d, rew_d, info_d]
            rows.append(row)

    print(f"compare: largest difference from an eager environment, {args.n_envs} worlds "
          f"(steps 1-3 of the recorded one run eagerly, step 4 is the first replay)")
    print(f"{'step':>5s} | {'recorded: obs':>14s} {'reward':>10s} {'info':>10s} | {'eager 2: obs':>13s} "
          f"{'reward':>10s} {'info':>10s}")
    for r in rows:
        print(f"{r[0]:5d} | {r[1]:14.2e} {r[2]:10.2e} {r[3]:10.2e} | {r[4]:13.2e} {r[5]:10.2e} {r[6]:10.2e}")
    print(f"recordings made: {envs['recorded'][0].n_step_captures}")
    for env, _ in envs.values():
        env.stop()


def time_config(args, name, capture, physics_only=False, resets=False):
    torch.manual_seed(args.seed)
    env = build(args, capture)
    if physics_only:
        env.capture_step = False
    dev = env._device
    mask = torch.ones(args.n_envs, dtype=torch.bool, device=dev)
    env.reset_all(mask)
    n_act = env.info.action_space.shape[0]
    action = torch.zeros(args.n_envs, n_act, device=dev)

    def run(n):
        for _ in range(n):
            action.normal_(0.0, 0.5)
            _, _, absorbing, _ = env.step_all(mask, action)
            if resets:
                done = absorbing | (env._episode_length >= env.info.horizon)
                if done.any():
                    env.reset_all(done)

    run(10)
    torch.cuda.synchronize()
    start = time.perf_counter()
    run(args.time_steps)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / args.time_steps * 1e3
    env.stop()
    return ms


def timing(args):
    print(f"time: {args.n_envs} worlds, {args.time_steps} steps, random actions, randomization on")
    for resets in (False, True):
        results = {}
        for name, capture, physics_only in (("eager", False, False), ("physics recorded by warp", True, True),
                                            ("whole step recorded by torch", True, False)):
            results[name] = time_config(args, name, capture, physics_only, resets)
        base = results["physics recorded by warp"]
        print(f"  {'with the resets of the fallen worlds' if resets else 'steps only'}:")
        for name, ms in results.items():
            print(f"    {name:30s} {ms:8.2f} ms/step   x{base / ms:5.2f} vs warp-recorded physics")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=("audit", "compare", "time"), default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-envs", type=int, default=None, help="default: 64 for audit/compare, 4096 for time")
    p.add_argument("--compare-steps", type=int, default=100)
    p.add_argument("--time-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    TorchUtils.set_default_device(args.device)
    cuda = torch.device(args.device).type == "cuda"
    todo = [args.only] if args.only else (["audit", "compare", "time"] if cuda else ["audit"])
    if not cuda and set(todo) - {"audit"}:
        raise SystemExit("compare and time need a CUDA device")

    n_envs = args.n_envs
    ok = True
    for what in todo:
        args.n_envs = n_envs or (4096 if what == "time" else 64)
        if what == "audit":
            ok = audit(args)
        elif what == "compare":
            compare(args)
        else:
            timing(args)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
