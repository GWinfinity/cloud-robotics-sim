# Learning Architecture

This page describes the training code that exists in the repository. There is
no `cloud_robotics_sim.learning` package and no built-in generic SAC, DAgger,
behavior-cloning, or diffusion-policy API.

## Current stack

The supported on-policy path is:

```text
VecTask
  └─ GenesisVectorizedEnv       one batched Genesis scene
       └─ RslRlVecEnvWrapper    gymnasium-style step -> rsl-rl VecEnv
            └─ CrsOnPolicyRunner
                 └─ rsl-rl PPO
```

| Component | Location | Responsibility |
|---|---|---|
| `VecTask` | `src/cloud_robotics_sim/core/vectorized.py` | Scene population, observations, actions, rewards, and termination |
| `GenesisVectorizedEnv` | `src/cloud_robotics_sim/core/vectorized.py` | Batched scene lifecycle, reset, step, and tensor validation |
| `FrankaPickCubeVecTask` | `src/cloud_robotics_sim/core/vec_tasks.py` | Reference manipulation task |
| `RslRlVecEnvWrapper` | `src/cloud_robotics_sim/core/vec_rsl_rl.py` | Observation groups, auto-reset, and timeout handling |
| `CrsOnPolicyRunner` | `src/cloud_robotics_sim/core/vec_rsl_rl.py` | PPO runner with self-describing checkpoints |
| Training CLI | `tools/train_vec_rl.py` | Task construction, PPO options, and run metadata |
| Evaluation CLI | `tools/eval_vec_policy.py` | Trained policy versus zero and random action baselines |

`rsl-rl` is optional. Install it explicitly rather than making every simulation
user install a training stack:

```bash
uv sync --extra rl
```

The lockfile currently selects rsl-rl 5.5.x. The adapter targets its 5.x
`VecEnv`, `TensorDict`, and split actor/critic checkpoint contracts.

## Train and evaluate

Run the repository tools directly. The top-level `crs train` and `crs eval`
commands are not implementations of this pipeline.

```bash
uv run python tools/train_vec_rl.py \
  --device cuda --envs 256 --iterations 200 \
  --reward-mode guided --hidden-dims 512,512 \
  --out outputs/rl/runs/franka_guided

uv run python tools/eval_vec_policy.py \
  --checkpoint outputs/rl/runs/franka_guided/model_200.pt \
  --device cuda --envs 16 --episodes 48
```

CPU execution is available with `--device cpu`, but is intended for smoke
tests rather than large-scale training.

A training run writes TensorBoard logs, `train_config.json`, and
`model_<iteration>.pt`. Checkpoint metadata includes the observation and
action dimensions, network configuration, task parameters, simulation
settings, seed, and package versions. Evaluation rebuilds the actor from that
metadata and writes `report.json` and `report.md`.

## Add a vectorized task

Implement `VecTask` rather than adding an algorithm-specific environment:

```python
from cloud_robotics_sim import GenesisVectorizedEnv, VecEnvConfig, VecTask


class MyTask(VecTask):
    num_observations = 24
    num_actions = 9

    def build_scene(self, scene):
        ...  # Add entities before scene.build().

    def setup(self, scene):
        ...  # Cache entities and allocate batched buffers.

    def reset(self, envs_idx=None):
        ...  # Return observations for the selected environments.

    def step(self, actions):
        ...  # Return obs, reward, terminated, truncated, extras.


env = GenesisVectorizedEnv(VecEnvConfig(num_envs=128), task=MyTask())
obs, infos = env.reset()
```

All hot-path tensors should have a leading environment dimension and remain on
the simulation device. `extras["success"]` is consumed by the rsl-rl adapter
and policy evaluation. Keep termination separate from timeout truncation so
PPO bootstraps values correctly at time limits.

## Imitation and world-model learning

`plugins/learn/supermimic/` is a separate, task-independent PyTorch algorithm
core for reference-motion imitation with a learned world model and imagined
rollouts. Its boundaries are `EnvProtocol` and `SuperMimicMdpProtocol`; it is
not an rsl-rl algorithm and does not require Genesis in its core. See its
README and `examples/toy_train.py` for the runnable reference task.

Other controllers and environment plugins may contain their own PPO, SAC, or
imitation implementations. They are plugin-specific code, not exports of a
single core `learning` API.

## Eden evaluation and adoption boundary

[Eden](https://github.com/embodied-ai-nexus/Eden), distributed as
[`eden-world`](https://pypi.org/project/eden-world/), is a robot-learning
application framework built on Genesis World. The
[Genesis World README](https://github.com/Genesis-Embodied-AI/genesis-world#what-is-genesis-world)
lists it as an application-layer example. It is developed in a separate
organization; this is official ecosystem visibility, not a requirement to
replace this project's environment or runtime layers.

Assessment on 2026-11-20, based on Eden 0.1.1:

| Area | Fit for this repository |
|---|---|
| Genesis compatibility | Strong: both Eden 0.1.1 and this project require `genesis-world==1.4.7` |
| Existing PPO path | Overlap: both use rsl-rl, but task configuration, wrappers, and checkpoint ownership differ |
| Task and robot coverage | Potentially valuable: typed task configs, MDP terms, robots, benchmarks, and deployment tools |
| Custom simulation work | Keep local: cloud runtime, device safety, custom solvers, dataset pipelines, and plugins are not replaced by Eden |
| SuperMimic | Keep separate: Eden's motion tasks do not replace this repository's world-model/BPTT learner |
| Maturity | Risk: 0.1.1 is an Alpha release; APIs and task results can still change |
| Python | Eden supports 3.12/3.13, while this repository also supports and tests 3.14 |
| Platform | Linux with NVIDIA GPUs is Eden's primary target; Windows is best-effort |
| Dependency resolution | Current locked Genesis, PyTorch, SciPy, and Gymnasium versions satisfy Eden's declared floors |

### Decision

Do not make Eden a default dependency and do not rewrite the repository around
it yet. Evaluate it as an optional application-layer pilot on Python 3.12 or
3.13 and a Linux NVIDIA host. Keep the existing rsl-rl path as the supported
baseline until the pilot demonstrates parity.

The pilot should:

1. Run an unmodified Eden reference task and verify training, evaluation, and
   checkpoint replay in an isolated environment.
2. Port only `FrankaPickCubeVecTask`, preserving action scaling, observation
   layout, reset distributions, rewards, success criteria, and simulation dt.
3. Compare at least three seeds against the existing PPO path using the same
   episode budgets; record success rate, return, throughput, and memory.
4. Verify checkpoint evaluation and export without depending on training-side
   globals. Do not assume existing checkpoints are portable between runners.
5. Test the required custom scene/solver hooks explicitly. Claims of broad
   Genesis solver support do not prove compatibility with this repository's
   plugin lifecycle.

Adopt Eden for new general-purpose RL tasks only if the pilot preserves task
semantics and operational reliability without forking Eden. A failed or
inconclusive pilot leaves the current stack unchanged. Regardless of the
outcome, the cloud runtime, safety-critical device models, domain-specific
solvers, and SuperMimic core remain separate modules.
