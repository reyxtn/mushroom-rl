"""
Trains Unitree locomotion policies (Go2, H2, or G1) in MuJoCo Warp using
MushroomRL's native Asymmetric Actor-Critic API (``RudinPPO.asymmetric`` /
``PPO.asymmetric``).

The actor reads only non-privileged observations stacked over
``--history-length`` steps (default 8), while the critic reads the full
observation (including privileged entries) stacked over
``--critic-history-length`` steps (default 1), using ``AsymmetricHistoryManager``
instead of a custom masked network wrapper.

Examples::

    python unitree_asymmetric_ac.py --robot go2 --seed 1
    python unitree_asymmetric_ac.py --robot h2 --seed 1 --tf32
    python unitree_asymmetric_ac.py --robot g1 --seed 1 --tf32
    python unitree_asymmetric_ac.py --robot go2 --seed 1 --epochs 2 --n-envs 256 --no-wandb  # smoke test
    python unitree_asymmetric_ac.py --robot h2 --seed 1 --critic-history-length 1 --history-length 8

Every seed writes to ``<run-dir>/seed_<seed>/``: ``walk.msh`` (best
checkpoint), ``walk_last.msh`` (latest evaluation checkpoint), ``walk.best``,
``walk.log``, ``config.txt``, and ``status``.

"""

import argparse
import ast
import logging
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import trange

from mushroom_rl.algorithms.actor_critic import PPO, RudinPPO
from mushroom_rl.approximators.parametric.networks import ActorNetwork
from mushroom_rl.core import Agent, Core, Logger
from mushroom_rl.environments.mujoco_warp_envs import G1Walk, Go2Walk, H2Walk
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.commands import UniformVelocityCommands
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.curriculum import Curriculum
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.g1.params import (
    RANDOMIZATION_OBS as G1_RANDOMIZATION_OBS,
)
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.go2.params import (
    GO2_COMMAND_GENERATOR,
    GO2_REWARD_WEIGHTS,
    RANDOMIZATION_OBS as GO2_RANDOMIZATION_OBS,
)
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.h2.params import (
    RANDOMIZATION_OBS as H2_RANDOMIZATION_OBS,
)
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.randomizer import RandomizationParams
from mushroom_rl.policy import GaussianTorchPolicy
from mushroom_rl.rl_utils.preprocessors import StandardizationPreprocessor
from mushroom_rl.utils.torch_utils import TorchUtils


# ----------------------------------------------------------------------
# Per-robot presets
# ----------------------------------------------------------------------

HUMANOID_DR_DEFAULTS = dict(
    ground_friction_factor=0.5,
    position_offset=0.015,
    add_com_displacement=(-0.05, 0.05),
    add_trunk_mass=(0.0, 0.0),
    p_gain_scale=(1.0, 1.0),
    d_gain_scale=(1.0, 1.0),
    max_delay=0.0,
    mixed_chance=0.0,
    reset_yaw_range=math.pi,
    reset_joint_noise=0.0,
    reset_base_velocity=0.0,
    joint_stiffness=(0.0, 0.0),
)

HUMANOID_PRIVILEGED = ("base_lin_vel", "foot_height", "foot_air_time", "foot_contact", "foot_force")

GO2_DR_DEFAULTS = dict(
    add_trunk_mass=(-2.0, 4.0),
    add_com_displacement=(-0.05, 0.05),
    p_gain_scale=(0.85, 1.15),
    d_gain_scale=(0.85, 1.15),
    ground_friction_factor=5.0 / 9.0,
    max_delay=0.02,
    mixed_chance=0.0,
    position_offset=0.04,
    reset_yaw_range=math.pi,
    reset_joint_noise=0.0,
    reset_base_velocity=0.0,
    joint_stiffness=(0.0, 0.0),
)

ROBOTS = {
    "go2": dict(
        env_cls=Go2Walk,
        randomization_obs=GO2_RANDOMIZATION_OBS,
        epochs=60,
        fits_per_epoch=50,
        eval_every=1,
        n_features=[512, 512, 256],
        critic_features=[256, 256, 128],
        dr_defaults=GO2_DR_DEFAULTS,
        privileged=("base_lin_vel", "base_pos", "actual_delay", "joint_calib_offset"),
        wandb_project="mushroom_rl_go2",
        curriculum=dict(
            command_steps=(1.0 / 3.0, 2.0 / 3.0),
            command_ranges=[(-1.0, 1.0), (-2.0, 2.0), (-2.5, 2.5)],
            delays=[0.010, 0.015, 0.020],
            tracking_steps=(1.0 / 9.0, 5.0 / 18.0),
            tracking_stds=(
                dict(lin_vel=0.5, lin_vel_slope=0.0, ang_vel=0.5, ang_vel_slope=0.0),
                dict(lin_vel=0.05, lin_vel_slope=0.2, ang_vel=0.1, ang_vel_slope=0.5),
            ),
        ),
        fractional_curriculum=True,
    ),
    "h2": dict(
        env_cls=H2Walk,
        randomization_obs=H2_RANDOMIZATION_OBS,
        epochs=1000,
        fits_per_epoch=10,
        eval_every=20,
        n_features=[512, 256, 128],
        critic_features=[512, 256, 128],
        dr_defaults=HUMANOID_DR_DEFAULTS,
        privileged=HUMANOID_PRIVILEGED,
        wandb_project="mushroom_rl_h2",
        curriculum=dict(
            command_steps=(0.5,),
            command_ranges=[
                dict(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5)),
                dict(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5)),
            ],
            delays=[0.0, 0.0],
        ),
        fractional_curriculum=True,
    ),
    "g1": dict(
        env_cls=G1Walk,
        randomization_obs=G1_RANDOMIZATION_OBS,
        epochs=1000,
        fits_per_epoch=10,
        eval_every=20,
        n_features=[512, 256, 128],
        critic_features=[512, 256, 128],
        dr_defaults=HUMANOID_DR_DEFAULTS,
        privileged=HUMANOID_PRIVILEGED,
        wandb_project="mushroom_rl_g1",
        curriculum=dict(
            command_steps=(0.5,),
            command_ranges=[
                dict(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5)),
                dict(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5)),
            ],
            delays=[0.0, 0.0],
        ),
        fractional_curriculum=True,
    ),
}


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

def actor_indices(mdp, privileged):
    """Returns the observation indices visible to the actor (all non-privileged entries)."""
    if not privileged:
        return None
    hidden = set(mdp.observation_indices(*privileged).tolist())
    return [i for i in range(mdp.info.observation_space.shape[0]) if i not in hidden]


def build_agent(mdp, args, batch_size, privileged):
    obs_shape = mdp.info.observation_space.shape
    observed = actor_indices(mdp, privileged)
    actor_obs_shape = (len(observed),) if observed is not None else obs_shape

    actor_input_shape = (args.history_length,) + actor_obs_shape if args.history_length > 1 else actor_obs_shape
    critic_input_shape = (
        (args.critic_history_length,) + obs_shape if args.critic_history_length > 1 else obs_shape
    )

    policy = GaussianTorchPolicy(
        ActorNetwork,
        actor_input_shape,
        mdp.info.action_space.shape,
        std_0=args.std_0,
        n_features=args.n_features,
        activation=args.activation,
        gain_scale=args.gain_scale,
    )

    adam = {"fused": True} if args.fused_adam else {}
    critic_params = dict(
        network=ActorNetwork,
        optimizer={"class": optim.Adam, "params": {"lr": args.critic_lr, **adam}},
        loss=F.mse_loss,
        n_features=args.critic_features,
        activation=args.activation,
        gain_scale=args.gain_scale,
        batch_size=batch_size,
        input_shape=critic_input_shape,
        output_shape=(),
    )

    actor_optimizer = {"class": optim.Adam, "params": {"lr": args.actor_lr, **adam}}
    if args.clip_grad_norm:
        actor_optimizer["clipping"] = {
            "method": torch.nn.utils.clip_grad_norm_,
            "params": {"max_norm": args.clip_grad_norm},
        }

    alg_params = dict(
        actor_optimizer=actor_optimizer,
        n_epochs_policy=args.n_epochs_policy,
        batch_size=batch_size,
        eps_ppo=args.eps_ppo,
        lam=args.lam,
        ent_coeff=args.ent_coeff,
        critic_fit_params=dict(n_epochs=args.n_epochs_critic),
        history_length=args.history_length,
    )
    if args.alg == "rudin":
        alg = RudinPPO
        alg_params.update(schedule="adaptive", desired_kl=args.desired_kl)
    else:
        alg = PPO

    agent = alg.asymmetric(
        mdp.info,
        policy,
        critic_params=critic_params,
        actor_indices=observed,
        critic_history_length=args.critic_history_length,
        **alg_params,
    )
    agent.add_agent_preprocessor(StandardizationPreprocessor(mdp.info, backend="torch"))
    return agent


def warm_start(agent, path, reset_std=None):
    """Copy policy, critic, and preprocessor state from a compatible saved agent."""
    loaded = Agent.load(path)
    for name, mine, theirs in (("policy", agent.policy, loaded.policy), ("critic", agent._V, loaded._V)):
        w = theirs.get_weights()
        if w.shape != mine.get_weights().shape:
            raise SystemExit(
                f"cannot warm-start the {name} from {path}: {w.shape[0]} weights saved, "
                f"{mine.get_weights().shape[0]} expected. The observation layout (privileged entries, "
                "history length) or the network size differs from the saved agent's."
            )
        mine.set_weights(w)
    agent._history_manager._preprocessors = loaded._history_manager._preprocessors
    if reset_std is not None:
        agent.policy._log_sigma.data.fill_(math.log(reset_std))


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------

def dataset_tracking(mdp, dataset):
    """Mean |v_xy - cmd| and |w_z - cmd| over the evaluation dataset, in m/s and rad/s, and the fall rate."""
    commands = dataset.state[:, mdp.observation_indices("commands")]
    lin_vel = dataset.state[:, mdp.observation_indices("base_lin_vel")]
    ang_vel = dataset.state[:, mdp.observation_indices("base_ang_vel")]
    lin_err = torch.linalg.norm(commands[:, :2] - lin_vel[:, :2], dim=1).mean().item()
    ang_err = (commands[:, 2] - ang_vel[:, 2]).abs().mean().item()
    n_episodes = max(int(dataset.n_episodes), 1)
    falls = dataset.absorbing.sum().item() / n_episodes
    return lin_err, ang_err, falls


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def parse_kv(items):
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def make_curriculum(mdp, preset, total_steps, enabled):
    cfg = preset["curriculum"]
    if preset["fractional_curriculum"]:
        kwargs = dict(
            cfg,
            command_steps=[int(round(f * total_steps)) for f in cfg["command_steps"]],
        )
        if "tracking_steps" in cfg:
            kwargs["tracking_steps"] = tuple(int(round(f * total_steps)) for f in cfg["tracking_steps"])
        else:
            kwargs["tracking_steps"] = (0, 1)
            kwargs["tracking_stds"] = None
    else:
        kwargs = dict(cfg)
    return Curriculum(mdp, enabled=enabled, **kwargs)


def make_env(args, preset, dr_params, privileged):
    env_kwargs = parse_kv(args.env_arg)
    dr_on = env_kwargs.pop("domain_randomization", not args.no_dr)

    params = dict(dr_params)
    if not dr_on:
        params["max_delay"] = 0.0

    common = dict(
        num_envs=args.n_envs,
        use_graph_capture=args.graph_capture,
        domain_randomization=dr_on,
        max_delay_limit=params["max_delay"],
        observed_randomization=tuple(n for n in privileged if n in preset["randomization_obs"]),
    )
    if args.robot == "go2":
        common["randomization_params"] = RandomizationParams(**params)
        common.setdefault("reward_weights", GO2_REWARD_WEIGHTS)
        common.setdefault("command_generator", UniformVelocityCommands(**GO2_COMMAND_GENERATOR))
    else:
        common["randomization_params"] = params

    if args.no_overflow_warnings:
        common.setdefault("warn_overflow", 0)
    common.update(env_kwargs)
    return preset["env_cls"](**common), dr_on, params, env_kwargs


def train(args, preset, seed_dir, dr_params, privileged):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    n_envs = args.n_envs
    n_steps_per_fit = n_envs * args.fragment_length
    n_steps = n_steps_per_fit * args.fits_per_epoch
    n_epochs = args.epochs
    batch_size = n_steps_per_fit // args.n_minibatches
    total_steps = n_epochs * args.fits_per_epoch * args.fragment_length

    mdp, dr_on, params, env_kwargs = make_env(args, preset, dr_params, privileged)
    curriculum = make_curriculum(mdp, preset, total_steps, enabled=not args.no_curriculum)

    actor_idx = actor_indices(mdp, privileged)
    actor_dim = len(actor_idx) if actor_idx is not None else mdp.info.observation_space.shape[0]
    critic_dim = mdp.info.observation_space.shape[0]
    print(
        f"[asymmetric-{args.robot}] actor obs {actor_dim} x {args.history_length}, "
        f"critic obs {critic_dim} x {args.critic_history_length}, "
        f"action {mdp.info.action_space.shape[0]}"
        + ("" if dr_on else ", randomization off")
        + ("" if args.no_curriculum else f"; best checkpoint looked for from step {curriculum.complete_at} on")
    )

    wandb_kwargs = None
    if args.wandb:
        run_name = Path(args.run_dir).name
        wandb_kwargs = Logger.default_wandb_kwargs(
            args.wandb_project,
            group=run_name,
            name=f"{run_name}-s{args.seed}",
            config=dict(
                robot=args.robot,
                seed=args.seed,
                init_agent=args.init_agent,
                n_envs=n_envs,
                n_epochs=n_epochs,
                n_steps_per_fit=n_steps_per_fit,
                batch_size=batch_size,
                alg=args.alg,
                asymmetric=True,
                history_length=args.history_length,
                critic_history_length=args.critic_history_length,
                privileged=list(privileged),
                tf32=args.tf32,
                domain_randomization=dr_on,
                dr_params=params,
                env_kwargs=env_kwargs,
                curriculum_enabled=not args.no_curriculum,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                std_0=args.std_0,
                ent_coeff=args.ent_coeff,
                n_epochs_critic=args.n_epochs_critic,
            ),
        )
    alg_name = "RudinPPO" if args.alg == "rudin" else "PPO"
    logger = Logger(
        f"{alg_name}_Asym_{mdp.name()}",
        results_dir=str(seed_dir / "logs"),
        seed=args.seed,
        wandb_kwargs=wandb_kwargs,
        console_log_level=logging.WARNING,
    )

    agent = build_agent(mdp, args, batch_size, privileged)
    if args.init_agent is not None:
        warm_start(agent, args.init_agent, reset_std=args.reset_std)
    core = Core(agent, mdp, callbacks_fit=[curriculum], logger=logger)

    log = open(seed_dir / "walk.log", "w")
    best = dict(J=-float("inf"))
    last = dict()

    def evaluate(epoch):
        dataset = core.evaluate(n_episodes=args.n_episodes_test, render=False)
        J = dataset.discounted_return.mean().item()
        R = dataset.undiscounted_return.mean().item()
        E = agent.policy.entropy().item()
        L = dataset.episodes_length.float().mean().item()
        V = agent._V(agent.history_manager.parse_initial_critic_state(dataset)).mean().item()
        lin_err, ang_err, falls = dataset_tracking(mdp, dataset)
        alive = 1.0 - falls
        cur = curriculum.state()
        logger.log_evaluation(
            epoch,
            J=J,
            R=R,
            entropy=E,
            mean_ep_len=L,
            V=V,
            lin_vel_err=lin_err,
            ang_vel_err=ang_err,
            alive_frac=alive,
            **cur,
        )
        line = (
            f"{time.strftime('%d/%m/%Y %H:%M:%S')} [INFO] Epoch {epoch} | J: {J} R: {R} entropy: {E} "
            f"mean_ep_len: {L} V: {V} lin_vel_err: {lin_err} ang_vel_err: {ang_err} alive_frac: {alive} "
            + " ".join(f"{k}: {v}" for k, v in cur.items())
        )
        log.write(line + "\n")
        log.flush()
        last.update(J=J, epoch=epoch, ep_len=L, lin_err=lin_err, alive=alive)
        agent.save(str(seed_dir / "walk_last.msh"))
        if curriculum.complete:
            logger.log_best_agent(agent, J)
            if J >= best["J"]:
                best.update(last)
        del dataset

    evaluate(0)
    for it in trange(n_epochs, leave=False, desc=f"{args.robot} s{args.seed}", ncols=80):
        core.learn(n_steps=n_steps, n_steps_per_fit=n_steps_per_fit)
        if (it + 1) % args.eval_every == 0 or it + 1 == n_epochs:
            evaluate(it + 1)
    log.close()

    out = seed_dir / "walk.msh"
    status = "ok"
    if "epoch" in best:
        ckpts = sorted((seed_dir / "logs").rglob("agent*-best.msh"), key=os.path.getmtime)
        if not ckpts:
            raise SystemExit("no checkpoint saved")
        shutil.copy(ckpts[-1], out)
    else:
        best = last
        agent.save(str(out))
        status = "schedule incomplete: last agent kept"
    (seed_dir / "walk.best").write_text(
        f"{best['epoch']} {best['J']} {best['ep_len']} {best['lin_err']} {best['alive']}\n"
    )
    print(
        f"[asymmetric-{args.robot}] done ({status}): epoch {best['epoch']} J={best['J']:.3f} "
        f"ep_len={best['ep_len']:.1f} lin_vel_err={best['lin_err']:.3f} alive={best['alive']:.3f} -> {out}"
    )

    logger.finish()
    mdp.stop()
    return status


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", choices=tuple(ROBOTS), required=True, help="Unitree robot to train (go2, h2, or g1)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-dir", default=None, help="sweep folder (default: runs/<robot>_asymmetric)")
    p.add_argument("--epochs", type=int, default=None, help="number of epochs (default: per-robot preset)")
    p.add_argument("--init-agent", default=None, help="checkpoint to warm-start from")
    p.add_argument(
        "--reset-std",
        type=float,
        default=None,
        help="policy std to reset to after a warm start (default: keep the checkpoint's)",
    )
    p.add_argument(
        "--env-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="environment constructor override (Python literal), e.g. --env-arg obs_noise=False",
    )

    g = p.add_argument_group("domain randomization")
    g.add_argument("--no-dr", action="store_true", help="disable domain randomization")
    g.add_argument(
        "--dr",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a RandomizationParams field, e.g. --dr position_offset=0.03",
    )
    g.add_argument("--no-curriculum", action="store_true", help="use final curriculum ranges from the first update")
    g.add_argument(
        "--privileged",
        nargs="*",
        default=None,
        help="observation entries only the critic sees (default: per-robot preset); pass none for symmetric obs",
    )

    g = p.add_argument_group("algorithm")
    g.add_argument("--alg", choices=("rudin", "ppo"), default="rudin")
    g.add_argument("--history-length", type=int, default=8, help="stacked observations read by the actor")
    g.add_argument("--critic-history-length", type=int, default=1, help="stacked observations read by the critic")
    g.add_argument("--n-envs", type=int, default=4096)
    g.add_argument("--fragment-length", type=int, default=24)
    g.add_argument("--fits-per-epoch", type=int, default=None, help="default: 50 for go2, 10 for h2/g1")
    g.add_argument("--n-minibatches", type=int, default=4)
    g.add_argument("--n-epochs-policy", type=int, default=5)
    g.add_argument("--n-epochs-critic", type=int, default=5)
    g.add_argument("--n-episodes-test", type=int, default=256)
    g.add_argument("--eval-every", type=int, default=None, help="default: 1 for go2, 20 for h2/g1")
    g.add_argument("--actor-lr", type=float, default=1e-3)
    g.add_argument("--critic-lr", type=float, default=1e-3)
    g.add_argument("--desired-kl", type=float, default=0.01)
    g.add_argument("--clip-grad-norm", type=float, default=1.0)
    g.add_argument("--eps-ppo", type=float, default=0.2)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--std-0", type=float, default=1.0)
    g.add_argument("--ent-coeff", type=float, default=0.01)
    g.add_argument("--n-features", type=int, nargs="+", default=None, help="actor MLP hidden sizes")
    g.add_argument("--critic-features", type=int, nargs="+", default=None, help="critic MLP hidden sizes")
    g.add_argument("--activation", default="elu")
    g.add_argument("--gain-scale", type=float, default=0.5)
    g.add_argument("--no-fused-adam", action="store_false", dest="fused_adam")

    g = p.add_argument_group("compute")
    g.add_argument("--device", default="cuda:0", help="cuda:0, or cpu for a slow smoke test without a GPU")
    g.add_argument("--tf32", action="store_true", help="enable TF32 matmuls on tensor cores")
    g.add_argument("--no-graph-capture", action="store_false", dest="graph_capture")
    g.add_argument("--no-overflow-warnings", action="store_true", help="suppress MuJoCo Warp overflow warnings")
    g.add_argument("--no-wandb", action="store_false", dest="wandb")
    g.add_argument("--wandb-project", default=None, help="default: mushroom_rl_<robot>")
    return p.parse_args()


def apply_preset_defaults(args, preset):
    if args.run_dir is None:
        args.run_dir = f"runs/{args.robot}_asymmetric"
    if args.epochs is None:
        args.epochs = preset["epochs"]
    if args.fits_per_epoch is None:
        args.fits_per_epoch = preset["fits_per_epoch"]
    if args.eval_every is None:
        args.eval_every = preset["eval_every"]
    if args.n_features is None:
        args.n_features = list(preset["n_features"])
    if args.critic_features is None:
        args.critic_features = list(preset["critic_features"])
    if args.privileged is None:
        args.privileged = list(preset["privileged"])
    if args.wandb_project is None:
        args.wandb_project = preset["wandb_project"]


def main():
    args = parse_args()
    preset = ROBOTS[args.robot]
    apply_preset_defaults(args, preset)

    if args.device == "cpu":
        args.graph_capture = False
        args.fused_adam = False
    else:
        assert torch.cuda.is_available(), "no CUDA device; pass --device cpu for a smoke test"
    TorchUtils.set_default_device(args.device)

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    dr_params = dict(preset["dr_defaults"])
    dr_params.update(parse_kv(args.dr))
    unknown = set(dr_params) - set(RandomizationParams().as_dict())
    if unknown:
        raise SystemExit(f"unknown --dr entries: {sorted(unknown)}")
    if "max_delay_steps" in dr_params:
        raise SystemExit("the latency is given in seconds: --dr max_delay=0.02, not max_delay_steps")
    privileged = tuple(n for n in args.privileged if n.lower() != "none")

    run_dir = Path(args.run_dir)
    seed_dir = run_dir / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    git = (
        subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
        or "unknown"
    )
    config_text = "\n".join(
        [
            f"robot={args.robot} alg={args.alg} asymmetric=True "
            f"history_length={args.history_length} critic_history_length={args.critic_history_length} "
            f"tf32={args.tf32} init_agent={args.init_agent}",
            f"epochs={args.epochs} fits_per_epoch={args.fits_per_epoch} n_envs={args.n_envs} "
            f"n_minibatches={args.n_minibatches} n_epochs_policy={args.n_epochs_policy} "
            f"n_epochs_critic={args.n_epochs_critic}",
            f"domain_randomization={not args.no_dr} curriculum_enabled={not args.no_curriculum} dr_params={dr_params}",
            f"privileged={list(privileged)}",
            f"env_arg={args.env_arg}",
            f"std_0={args.std_0} ent_coeff={args.ent_coeff} actor_lr={args.actor_lr} critic_lr={args.critic_lr} "
            f"activation={args.activation} n_features={args.n_features} critic_features={args.critic_features}",
            f"git={git}",
            "",
        ]
    )
    (seed_dir / "config.txt").write_text(config_text)
    if not (run_dir / "config.txt").exists():
        (run_dir / "config.txt").write_text(config_text)

    try:
        status = train(args, preset, seed_dir, dr_params, privileged)
    except Exception as e:  # noqa: BLE001 - recorded in status for the sweep
        (seed_dir / "status").write_text(f"failed: {type(e).__name__}: {e}\n")
        raise
    (seed_dir / "status").write_text(status + "\n")


if __name__ == "__main__":
    main()
