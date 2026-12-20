---
orphan: true
---

# Custom algorithms

Keep an algorithm's networks, rollout, losses, numerical update and learning
loop in one module. Select it with an explicit `AlgorithmDefinition`; there
is no registry or algorithm-name dispatch.

For a complete implementation, download
{download}`maddpg.py <../demonstration_projects/ev_charging/algorithms/maddpg.py>` and
{download}`hems_maddpg.py <../docs/tutorials/examples/hems_maddpg.py>`.
{doc}`how-to/maddpg` gives the equations and the commands to
initialize data, verify it, train, evaluate and plot dispatch. Do not replace
the example's objective with a toy loss just to exercise the interface.

## Public boundaries

| Object | Responsibility |
| --- | --- |
| `TrainingConfig` | User-facing hyperparameters, extending `BaseTrainingConfig`. |
| Learner state | Fixed-shape JAX pytree containing parameters, optimizer state, explicit PRNG keys and any replay state. |
| `Learner` | Numerical `initialize` and `update` functions, policy construction/export and full-state serialization. |
| `Policy` | Inference-only actions and policy state; no optimizer or trainer. |
| `learn` | Algorithm-local host loop: read profile batches, call updates and choose recording boundaries. |
| `AlgorithmDefinition` | Connect the config class, `learn`, learner builder and policy decoder. |

These interfaces are provisional. When reading a built-in algorithm or the
MADDPG example, start with the networks and follow the rollout, targets or
advantages, losses, update, learning function and algorithm definition.

## Numerical update

`initialize(key)` returns a learner state. Use the supplied key; do not
capture a seed when building the learner. `update(state, episode_batch)` returns
the next state and `TrainingMetrics`.

Each profile leaf in `EpisodeBatch` is a float32 array with shape
`(B, P_group, T)`: episodes per update, retained source profiles, episode
time. Shapes and pytree structure stay fixed across compiled updates.
Resolve files, profile assignments and network layouts before entering JAX.

An algorithm can define `episode_batch_size` in its config and pass the resolved
size to `Learner.episode_batch_size`. `None` uses `config.num_parallel_envs`.
The config is also the source for saved-run input shapes during evaluation.
GradMA and GradMAP use this field to accumulate parallel groups before an
optimizer step. When calling a learner directly, request its complete batch:
`provider.batches(batch_size=learner.episode_batch_size or config.num_parallel_envs, ...)`.

The numerical update can use `jit`, `vmap` and `scan`; it must not perform
file I/O, host logging or Python mutation. Keep the rollout and learning-batch
records local to the algorithm. Construct Optax optimizers beside the update
so learning rates and gradient clipping remain visible.

## Algorithm-local learning loop

Each algorithm file defines its own `learn(runs, *, sweep_id=None)`.
The entry point receives prepared `TrainingRun` records and returns one
`TrainingResult` per run. It is a host function, not a jittable training kernel.

The MADDPG example's `learn` and `_update_chunk` contain the complete loop.
They read one profile batch and execute one numerical update at a time.
An optional seed `vmap` batches independent learner states; it does not stack
a whole chunk of data or compile the Python loop.

Small operations in `sageflex.algorithm_tools.training` handle the run shell:

- `start_training_run` opens tracking and evaluates the initial policy;
- `record_training_chunk` updates counters, records metrics, saves checkpoints
  and evaluates at the configured boundaries;
- `finish_training_runs` publishes final policies and results;
- `update_seeds` batches one numerical update across independent seeds.

These operations do not choose the loss, rollout or update schedule. Copy and
edit the local learning loop when a research algorithm needs another schedule;
do not inherit another algorithm's loop.

## Optional environment-axis parallelism

Use the same batched physics entry points as the MADDPG example:

```python
import jax
from sageflex.env_tools.parallel import environment_batch_functions

reset_environments, step_environments, jit_shardings = environment_batch_functions(
    env, config.training_device_ids,
)
compiled_update = jax.jit(update, **jit_shardings)
```

Here `update(state, episode_batch)` calls those reset/step functions instead
of its own environment `vmap`. Their array axes remain `(B, ...)` with the
global `B`; do not divide the loss or learning rate by the device count.
Keep parameters and optimizer updates outside a per-device mapping. The helper
places physics, not the algorithm's loss, clipping, sampling or host loop.
`None` returns the ordinary `vmap` functions with no mesh.
See {doc}`training` for the experimental status and hardware requirements.

## Policy and checkpoints

`build_policy(state)` selects inference parameters without copying the full
learner state to the host. `export_policy(state, metadata)` serializes only
that subset. Evaluation reconstructs the policy through
`AlgorithmDefinition.load_policy`, not by rebuilding the optimizer.

`Policy.act_arrays` consumes an `ArrayTimeStep` and the evaluator's explicit
key. It returns flat agent-order actions, next policy state and diagnostics.
Actions have shape `(*batch, sum(U_agent))`: float32 for continuous actions,
int32 for categorical actions. Respect the action specs and leading batch axes.
`Policy.act` is the external dictionary interface; it should call the same
equations through `act_arrays`, not implement a second policy. The small
`array_policy_time_step` and `agent_action_dict` functions in
`sageflex.agents.batching` handle this boundary. Custom policies must implement
the array interface; the evaluator has no algorithm-name or legacy fallback.
A stateful policy resets its carry using the episode-start mask.
`prepare_episode` receives the declared episode context; it must not expose
future data that the policy is not allowed to observe.

The numerical evaluator and policy trace collector share
`sageflex.evaluation.rollouts.scan_policy_episode`. It runs one episode with
the complete device/network transition. A pure `record_step` selects which
outputs to retain; it cannot change actions or state. Episode preparation and
physical reset remain outside this scan. The returned validity mask excludes
filler rows, while the terminating transition remains valid.

Exact resume stores the full learner state, counters and episode cursor.
For one top-level `rng` field, use
`serialize_learner_state` and `restore_learner_state` from
`sageflex.algorithm_tools.checkpoints`. They preserve typed and legacy JAX
keys. Another RNG layout needs an explicit serializer.

## Select a local module

The supplied experiment file imports `MADDPG` from its sibling `maddpg.py`
and assigns that object to `config["algorithm"]`. The config loader reads
its `config_class`; training calls `build_learner` then `learn`;
saved-run evaluation calls `load_policy`.

Keep project files outside the installed package, for example in the ignored
`projects/maddpg/` directory used by the tutorial. Runs capture imported local
source under `local_source/`. Use ordinary static imports for portable
artifacts.

## Small shared components

| Component | Module | Contract |
| --- | --- | --- |
| Gaussian sampling/statistics | `algorithm_tools.distributions` | Explicit key; sum log probability and entropy over the action axis. |
| GAE | `algorithm_tools.advantages` | Matching `(T, ...)` arrays, a final `(...)` value and validity masks. |
| Gaussian network | `agents.networks` | Caller chooses dimensions, activation and initialization. |
| Execution groups | `agents.batching` | Exact compatible shapes; parameter sharing is explicit. |
| Rollout operations | `algorithm_tools.rollout` | Episode slicing, observation assembly and validity masks; no loss. |

## Check the implementation

Use focused checks for one eager update, one jitted update, policy
serialization, checkpoint resume and evaluator action shapes. Check numerical
values for a small objective that can be computed by hand. Do not add a test
for each private helper.

For pathwise algorithms, state the differentiated action coordinates and
scalarized outputs. Compare derivatives with finite differences at
representative operating points. Report non-finite gradients and failed
power-flow convergence; a network's name is not a derivative guarantee.

Next: {doc}`how-to/maddpg`.
