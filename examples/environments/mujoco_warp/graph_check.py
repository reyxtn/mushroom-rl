"""
Checks of the step and the reset of a MuJoCo Warp environment recorded as torch CUDA graphs (use_graph_capture=True).

    python examples/environments/mujoco_warp/graph_check.py --env go2            # everything the device allows
    python examples/environments/mujoco_warp/graph_check.py --env h2 --only audit --device cpu
    python examples/environments/mujoco_warp/graph_check.py --env hopper --only time --n-envs 4096

    for e in hopper walker cheetah ant ant-contacts go2 h2 g1; do
        python examples/environments/mujoco_warp/graph_check.py --env $e
    done

audit    runs a few eager steps and resets with every part of them switched on and reports what a recording cannot
         hold: reads back to the host (.item(), bool(tensor), nonzero, boolean-mask indexing), tensors built from
         Python data, and state that is reassigned instead of updated in place. Any device.
compare  steps a recorded and an eager environment with the same actions and prints how far apart they drift, next
         to two eager environments (the GPU simulation is not bit-reproducible). Twice: with the randomness off and
         no resets, then with everything on (noise, pushes, resampled commands, resets of some worlds every 10
         steps) and the same seed before every call. CUDA only.
time     milliseconds per step: eager, physics recorded by Warp (what use_graph_capture did at first), the step
         recorded by torch, and the step and the reset recorded by torch; without resets, and with the resets of
         the fallen worlds a training run does. Last, with the other setting of capture_early_exit, the early exit
         of the constraint solver, than the one of the environment. CUDA only.

Without --only, the comparison is then repeated with that other setting. --early-exit on|off sets it for a run.

"""

import argparse
import time
import traceback
from pathlib import Path

import mujoco
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import mushroom_rl
from mushroom_rl.environments.mujoco_warp_envs import G1Walk, Go2Walk, H2Walk
from mushroom_rl.environments.mujoco_warp_envs.locomotion import AntWarp, HalfCheetahWarp, HopperWarp, Walker2DWarp
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.commands import UniformVelocityCommands
from mushroom_rl.environments.mujoco_warp_envs.locomotion.unitree.go2 import params as go2_params
from mushroom_rl.utils.torch_utils import TorchUtils

aten = torch.ops.aten
REPO = str(Path(__file__).resolve().parents[3])

HOST_READS = {aten.nonzero, aten._local_scalar_dense, aten.is_nonzero, aten.masked_select, aten.equal,
              aten._unique2, aten.unique_dim, aten.unique_consecutive}
INDEXING = {aten.index, aten.index_put, aten.index_put_, aten._index_put_impl_}
FROM_PYTHON = {aten.lift_fresh, aten.lift_fresh_copy}

# Every randomized quantity the Unitree robots can show the critic.
RANDOMIZATION_OBS = go2_params.RANDOMIZATION_OBS

# The environments: class, whether it is a Unitree robot (commands, randomization, observation noise), and the
# constructor arguments of the audit, which switch on every part of the step.
ENVS = {
    "hopper": dict(cls=HopperWarp, unitree=False, audit={}),
    "walker": dict(cls=Walker2DWarp, unitree=False, audit={}),
    "cheetah": dict(cls=HalfCheetahWarp, unitree=False, audit={}),
    "ant": dict(cls=AntWarp, unitree=False, audit={}),
    "ant-contacts": dict(cls=AntWarp, unitree=False, audit={}, always=dict(use_contact_forces=True)),
    "go2": dict(cls=Go2Walk, unitree=True,
                audit=dict(reward_weights={k: 1e-3 for k in go2_params.OPTIONAL_REWARD_TERMS})),
    "h2": dict(cls=H2Walk, unitree=True, audit={}),
    "g1": dict(cls=G1Walk, unitree=True, audit={}),
}

# Reassigned by the step of the Unitree robots, but written before they are read in the same step.
EXEMPT = ("_reward_info", "_contacts_now")


def where_in_repo():
    for frame in reversed(traceback.extract_stack()):
        if frame.filename.startswith(REPO) and not frame.filename.endswith("graph_check.py"):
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
        if key.split(".")[-1].split("[")[0] in exempt or key.startswith(("_graphs", "_capture")):
            continue
        if key in before and before[key] != value:
            changed.append(f"{key} ({value[0]} {'reassigned' if value[0] != 'number' else 'changed'})")
    return changed


def build(args, capture, **overrides):
    spec = ENVS[args.env]
    kwargs = dict(num_envs=args.n_envs, use_graph_capture=capture)
    kwargs.update(spec.get("always", {}))
    kwargs.update(overrides)
    # An environment makes MuJoCo raise on warnings, which aborts the loading of a model that warns (the HalfCheetah
    # with MuJoCo 4) for every environment built after the first.
    mujoco.set_mju_user_warning(None)
    env = spec["cls"](**kwargs)
    if args.early_exit is not None:
        env.capture_early_exit = args.early_exit == "on"
    return env


def exit_name(early_exit):
    return "solver early exit kept" if early_exit else "solver early exit left out"


def random_action(env, like, generator=None):
    low = torch.as_tensor(env.info.action_space.low, dtype=like.dtype, device=like.device)
    high = torch.as_tensor(env.info.action_space.high, dtype=like.dtype, device=like.device)
    noise = torch.randn(like.shape, generator=generator).to(like.device) if generator is not None \
        else torch.randn_like(like)
    return torch.clamp(0.5 * noise, low, high)


def audit(args):
    spec = ENVS[args.env]
    kwargs = dict(spec["audit"])
    if spec["unitree"]:
        # Every part of the step on: randomization with pushes and a delay redrawn every step, observation noise,
        # every randomized quantity observed, commands resampled on a timer, standing, slow and turning worlds.
        kwargs.update(
            obs_noise=True, observed_randomization=RANDOMIZATION_OBS,
            command_generator=UniformVelocityCommands(command_resampling_time_range=(0.05, 0.1),
                                                      rel_heading_envs=0.5, rel_standing_envs=0.2,
                                                      frac_rotating_envs=0.2, frac_low_speed_envs=0.2),
            randomization_params=dict(push_probability=0.5, push_min_episode_length=0, mixed_chance=0.5))
    env = build(args, False, **kwargs)
    dev = env.info.device
    mask = torch.ones(args.n_envs, dtype=torch.bool, device=dev)
    env.reset_all(mask)
    action = torch.zeros(args.n_envs, env.info.action_space.shape[0], device=dev)
    env.step_all(mask, action)

    problems = []
    worlds = torch.arange(args.n_envs, device=dev)
    # Both ways the pushes of the Unitree robots are timed.
    for interval in ((None, (0.04, 0.08)) if spec["unitree"] else (None,)):
        if spec["unitree"]:
            env.randomizer.params["push_interval_range"] = interval
        before = state_of(env)
        with Audit() as recorder:
            for i in range(3):
                env.step_all(mask, action)
                env.reset_all(worlds % 3 == i)
            env.reset_all(torch.zeros_like(mask))
        problems += changed_state(before, state_of(env), EXEMPT)
        for (reason, where), count in sorted(recorder.found.items()):
            problems.append(f"{reason}: {where}  (x{count})")
    env.stop()

    print(f"audit of {args.env}, steps and resets:", "nothing found" if not problems else f"{len(problems)} problems")
    for line in dict.fromkeys(problems):
        print("   ", line)
    return not problems


def fixed_commands(env, seed):
    """Every world gets its own constant command, never resampled, never standing."""
    gen = torch.Generator().manual_seed(seed)
    g = env.command_generator
    g._commands[:, :3] = (torch.rand(env._num_envs, 3, generator=gen) * 2 - 1).to(env.info.device)
    g._is_heading_env[:] = False
    g._is_standing_env[:] = False
    g._environments_to_resample = lambda env_mask: torch.zeros_like(env_mask)


def compare_run(args, everything):
    """
    Step a recorded and two eager environments with the same actions. With ``everything``, all the randomness is on,
    some worlds are reset every 10 steps and every call is given the same seed in the three environments.

    """
    spec = ENVS[args.env]
    kwargs = {}
    if spec["unitree"] and everything:
        kwargs = dict(obs_noise=True, randomization_params=dict(push_interval_range=None, push_probability=0.2,
                                                                push_min_episode_length=0, mixed_chance=0.5))
    elif spec["unitree"]:
        kwargs = dict(obs_noise=False, randomization_params=dict(push_interval_range=None, push_probability=0.0,
                                                                 mixed_chance=0.0))
    envs = {}
    for name, capture in (("recorded", True), ("eager", False), ("eager 2", False)):
        torch.manual_seed(args.seed)
        env = build(args, capture, **kwargs)
        env._model_wp.opt.graph_conditional = env.capture_early_exit  # as recorded
        mask = torch.ones(args.n_envs, dtype=torch.bool, device=env.info.device)
        torch.manual_seed(args.seed + 1)
        env.reset_all(mask)
        if spec["unitree"] and not everything:
            fixed_commands(env, args.seed)
        envs[name] = (env, mask)

    def largest(out, other, k):
        if k == "info":
            return max((out[other][3][i] - out["eager"][3][i]).abs().max().item() for i in out["eager"][3])
        return (out[other][k].float() - out["eager"][k].float()).abs().max().item()

    gen = torch.Generator().manual_seed(args.seed + 2)
    ref = envs["eager"][0]
    worlds = torch.arange(args.n_envs, device=ref.info.device)
    like = torch.zeros(args.n_envs, ref.info.action_space.shape[0], device=ref.info.device)
    rows, reset_diff, n_resets = [], dict.fromkeys(("recorded", "eager 2"), 0.0), 0
    for step in range(1, args.compare_steps + 1):
        action = random_action(ref, like, gen)
        out = {}
        for name, (env, mask) in envs.items():
            if everything:
                torch.manual_seed(1000 * args.seed + 2 * step)
            out[name] = env.step_all(mask, action)
        if step in (1, 2, 3, 4, 5, 10, 20, 50, 100, 200) or step == args.compare_steps:
            rows.append([step] + [largest(out, other, k) for other in ("recorded", "eager 2") for k in (0, 1, "info")])
        if everything and step % 10 == 0:
            # The worlds fallen in any of the three, and a fifth of the others.
            done = worlds % 5 == (step // 10) % 5
            for o in out.values():
                done = done | o[2]
            obs = {}
            for name, (env, _) in envs.items():
                torch.manual_seed(1000 * args.seed + 2 * step + 1)
                obs[name] = env.reset_all(done)[0]
            n_resets += 1
            for other in reset_diff:
                reset_diff[other] = max(reset_diff[other], (obs[other] - obs["eager"]).abs().max().item())

    recorded = envs["recorded"][0]
    counts = (recorded.n_step_captures, recorded.n_reset_captures, exit_name(recorded.capture_early_exit))
    for env, _ in envs.values():
        env.stop()
    return rows, reset_diff, n_resets, counts


def compare(args):
    for everything in (False, True):
        rows, reset_diff, n_resets, counts = compare_run(args, everything)
        what = "everything on, resets every 10 steps, the same seed before every call" if everything \
            else "randomness off, no resets"
        print(f"compare of {args.env}, {counts[2]}, {what}: largest difference from an eager environment, "
              f"{args.n_envs} worlds (steps 1-3 of the recorded one run eagerly, step 4 is the first replay)")
        print(f"{'step':>5s} | {'recorded: obs':>14s} {'reward':>10s} {'info':>10s} | {'eager 2: obs':>13s} "
              f"{'reward':>10s} {'info':>10s}")
        for r in rows:
            print(f"{r[0]:5d} | {r[1]:14.2e} {r[2]:10.2e} {r[3]:10.2e} | {r[4]:13.2e} {r[5]:10.2e} {r[6]:10.2e}")
        if everything:
            print(f"observations returned by the {n_resets} resets (the first 2 of the recorded one run eagerly): "
                  f"recorded {reset_diff['recorded']:.2e}, eager 2 {reset_diff['eager 2']:.2e}")
        print(f"recordings made: {counts[0]} of the step, {counts[1]} of the reset")


def time_config(args, capture, step=True, reset=True, resets=False, other_exit=False):
    torch.manual_seed(args.seed)
    env = build(args, capture)
    env.capture_step, env.capture_reset = step, reset
    if other_exit:
        env.capture_early_exit = not env.capture_early_exit
    dev = env.info.device
    mask = torch.ones(args.n_envs, dtype=torch.bool, device=dev)
    env.reset_all(mask)
    action = torch.zeros(args.n_envs, env.info.action_space.shape[0], device=dev)
    unitree = ENVS[args.env]["unitree"]

    def run(n):
        for _ in range(n):
            _, _, absorbing, _ = env.step_all(mask, random_action(env, action))
            if resets:
                done = absorbing | (env._episode_length >= env.info.horizon) if unitree else absorbing
                if done.any():
                    env.reset_all(done)

    run(10)
    torch.cuda.synchronize()
    start = time.perf_counter()
    run(args.time_steps)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / args.time_steps * 1e3
    early_exit = env.capture_early_exit
    env.stop()
    return ms, early_exit


def report(what, error):
    print(f"{what} failed: {type(error).__name__}: {error}")
    if error.__cause__ is not None:
        print(f"  caused by {type(error.__cause__).__name__}: {str(error.__cause__)[:300]}")


def timing(args):
    print(f"time of {args.env}: {args.n_envs} worlds, {args.time_steps} steps, random actions")
    configs = (("physics recorded by warp", True, False, False), ("eager", False, False, False),
               ("step recorded by torch", True, True, False), ("step and reset recorded by torch", True, True, True))
    base = {}

    def row(name, ms, resets):
        print(f"    {name:62s} {ms:8.2f} ms/step   x{base[resets] / ms:5.2f} vs warp-recorded physics", flush=True)

    for resets in (False, True):
        print(f"  {'with the resets of the fallen worlds' if resets else 'steps only'}:")
        for name, capture, step, reset in configs:
            if not resets and reset:
                continue  # the same as the row before when nothing is reset
            ms, early_exit = time_config(args, capture, step, reset, resets)
            base.setdefault(resets, ms)
            row(name if not step else f"{name}, {exit_name(early_exit)}", ms, resets)

    # Last, as a recording that fails can leave the device unusable for the rest of the run.
    print("  the other setting of capture_early_exit, steps only and then with resets:")
    try:
        for resets in (False, True):
            ms, early_exit = time_config(args, True, True, True, resets, other_exit=True)
            row(f"step and reset recorded by torch, {exit_name(early_exit)}", ms, resets)
    except Exception as error:
        report("    it", error)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=tuple(ENVS), default="go2")
    p.add_argument("--only", choices=("audit", "compare", "time"), default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-envs", type=int, default=None, help="default: 64 for audit/compare, 4096 for time")
    p.add_argument("--compare-steps", type=int, default=100)
    p.add_argument("--time-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--early-exit", choices=("on", "off"), default=None,
                   help="capture_early_exit of the recorded environments, instead of the one of their class")
    args = p.parse_args()

    imported = Path(mushroom_rl.__file__).resolve().parent
    if not str(imported).startswith(REPO):
        script = Path(__file__).resolve().relative_to(REPO)
        raise SystemExit(f"mushroom_rl is imported from {imported}, not from this checkout ({REPO}).\n"
                         f"Run from the repository root with: PYTHONPATH=$PWD python {script}")

    TorchUtils.set_default_device(args.device)
    cuda = torch.device(args.device).type == "cuda"
    todo = [args.only] if args.only else (["audit", "compare", "time"] if cuda else ["audit"])
    if not cuda and set(todo) - {"audit"}:
        raise SystemExit("compare and time need a CUDA device")

    n_envs = args.n_envs
    ok = True
    for what in todo:
        args.n_envs = n_envs or (4096 if what == "time" else 64)
        try:
            if what == "audit":
                ok = audit(args) and ok
            elif what == "compare":
                compare(args)
            else:
                timing(args)
        except Exception as error:
            # The checks that follow still run, although a recording that fails can leave the device unusable.
            report(f"{what} of {args.env}", error)
            ok = False
    if args.only is None and cuda and args.early_exit is None:
        args.n_envs = n_envs or 64
        args.early_exit = "off" if ENVS[args.env]["cls"].capture_early_exit else "on"
        try:
            compare(args)
        except Exception as error:
            report(f"compare of {args.env} with --early-exit {args.early_exit}", error)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
