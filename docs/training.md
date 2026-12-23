---
orphan: true
---

# Training and model selection

Call {py:func}`sageflex.train` with an experiment configuration. SAGEflex
records the policy, metrics and checkpoints in a run directory. Use
validation episodes to choose a policy and reserve the test set for
[evaluation](evaluation.md).

[CPU quickstart](quickstart.md) · [Training options](reference/configuration.rst) ·
[Training notebooks](tutorials/index.md#2-train-a-policy)

## Start one run

In a research project, save the [HEMS example](how-to/configure-experiment.md)
as `conf/ippo.py`. Initialize and verify its profiles before training.

```shell
uv run sageflex init-data --config conf/ippo.py
uv run sageflex verify-data data/hems \
  --config conf/ippo.py
uv run sageflex train conf/ippo.py
```

The last line prints `Run bundle: results/runs/<run>`. Keep that directory: it is the
source of truth for evaluation, resume, metrics, configuration, source, data,
and optional tracking.

Python invokes the same workflow after data setup:

```python
import sageflex

config = sageflex.load_config("conf/ippo.py")
config.learning_rate = 0.001
training = sageflex.train(config)
print(training.run_directory)
```

The same edits work on configurations created in a notebook. Each call to
`train` saves the final settings before the first update. See
{doc}`reference/run-artifacts` for the run format.

## Custom profile providers

`sageflex.build_episode_provider(config, purpose="training")` constructs only
the profile reader, without an environment or learner. Close it after use.
`build_experiment` uses this function before constructing the environment.

For a project-specific reader, set `episode_provider_factory` in the Python
config to an importable function. Its signature is:

```python
def provider_factory(config, *, purpose, config_path, data_path, saved_split_episode_ids):
    ...
```

It must return a `BaseEpisodeProvider` with dataset identity, resolved profile
mapping, chronological split IDs, training-only normalization, resumable
`batches`/`restore_batches`, and the metadata fields declared on that class.
Implement `get_episode_profiles` and `get_episode_metadata`; the base class
combines them in `get_episode`. For state-carry evaluation, implement
`contiguous` with the source's continuous-segment boundaries.
Forward the saved split IDs and any data-path override when constructing the
underlying reader. The run's `config.py` imports the factory from your
project. Keep the factory module available so evaluation and resume can
rebuild the reader.

The CS4 example is `demonstration_projects/case_study_4/scripts/run.py`.
Its independent-feeder data mapping stays in the benchmark, while training and
checkpointing use the standard runner. This interface is provisional.

## Paired training baselines

GradMA/GradMAP accept `record_episode_batches=True` (default: `False`). Each
completed update writes `episode_batches/00000001.json`, etc., with ordered
source episode IDs (including duplicates), the parent PRNG key, episode length,
and dataset fingerprint. Warmup is not recorded. Resume discards records past
the restored checkpoint and writes the re-executed updates again.

`sageflex.algorithm_tools.rollout.episode_gradient_keys` is the shared key
rule used by both learners and paired baselines: split the parent into next,
reset, step, and noise keys; then split reset across `E` episodes and step
across `(T, E)`. Sample these keys for the full effective batch **before**
dividing it across devices or accumulation groups. The record's
`key_rule="episode_gradient_keys-v1"` identifies this ordering.

See `demonstration_projects/case_study_4/scripts/learning_curves.py` for a zero-
control baseline that reads these records instead of guessing the training
stream. This is an optional research output, not part of the numerical update.

## What one update means

`num_parallel_envs=B` environment instances run simultaneously. Each collects
`steps_per_environment_per_update=T` steps. The algorithm therefore receives
`B×T` transitions per learner update. Increasing `B` increases work per update
and may improve accelerator utilization. The same number of updates then uses
more transitions, so it is not an equal-data comparison.

GradMA and GradMAP can instead set `episode_batch_size=E`: each update uses
`E` complete episodes in groups of `B` parallel environments. `E` must be an
integer multiple of `B`. The default, `None`, uses `E=B`.
For example, `num_parallel_envs=5, episode_batch_size=10` accumulates two
groups before clipping and applying Adam. GradMAP accumulates across all
groups for every proximal step. See {doc}`reference/algorithms` for the
normalization, dual-update and memory semantics.

Current PPO, QMIX, GradMA, and GradMAP definitions require
`T == episode_length` because every update resets its scenario. `hours`
and `dt` define that horizon exactly. Static shapes, profile assignments,
device batches, and neural execution groups are resolved before compilation.

`updates_per_chunk` controls how many learner updates run before normal host
logging, validation, and checkpoint boundaries. Each algorithm's `learn` function
owns this Python loop. It reads one episode batch
and calls `learner.update` on each iteration. It does not stack an entire chunk
of profile inputs or compile the outer loop with `scan`.

With `num_parallel_seeds > 1` in a sweep, the learning loop applies `vmap` to one
learner update across independent seed states. Data loading stays in the Python
loop. Single-seed training calls `learner.update` directly.

Before the discarded warmup, the runner commits new or restored learner state
to its initialized device layout. With explicit `training_device_ids`, it uses
the replicated learner layout on that environment mesh. This keeps device
binding consistent across updates without changing state values or random
streams.

## Split environments across local GPUs

This opt-in path is **experimental**. Set these fields in a Python config:

```python
num_parallel_envs=500,       # Global batch, not 500 per GPU.
training_device_ids=(0, 1),  # Two same-model local GPUs; 250 episodes each.
```

`training_device_ids=None` is the default and keeps single-device execution.
Indices refer to `jax.local_devices()` after `CUDA_VISIBLE_DEVICES` filtering.
The global batch must divide evenly across the selected devices. Use one host
with same-model GPUs; heterogeneous GPUs and multi-host launch are not supported.

Each device holds the **complete** network, policies and optimizer state.
Only environment rows are partitioned. Global gradients and valid-step counts
are reduced before the existing gradient clipping and Adam update. GradMAP's
proximal statistics and primal-dual multipliers use the same global reduction.
Seeds, profile assignments, chronological splits and data volume do not change.
The public agent dictionary interfaces remain unchanged.

All built-in learners and the MADDPG example use this path. QMIX and MADDPG
retain a replicated global replay buffer; this is not a replay-memory saving.
Validation and saved-run evaluation retain their existing execution path.

To try this layout with a distribution network, start with the
[IEEE13 GradMAP tutorial](tutorials/2_08_training_distnet_gradmap.ipynb).
Set `training_device_ids` in the experiment configuration before training.
The default JAX-native power flow solver supports this layout.

Use matching GPUs. Each must have room for the full network and all
policy parameters. The [fleet study](reproducibility/index.md#fleet-control)
shows how this layout works with independent policies.

## Startup and recording

Startup executes one discarded update to compile and warm up the learner. The
saved learner state and episode cursor remain unchanged. The reported
`compile_seconds` includes this warm-up, not just compilation. Include startup
when comparing total run time.

`log_each_update=True` prints metrics after each update. This requires a host
synchronization. Keep it disabled when individual update logs are not needed.

Validation builds an inference policy directly from the current learner state.
The runner transfers the complete state, including any replay buffer, to the
host only when saving a resumable checkpoint; exporting a policy serializes
inference parameters only.

## Select a policy without test leakage

The default `selection_strategy="final"` selects the last training policy
directly. It needs no validation split, validation seeds or feasibility tolerance.

With `selection_strategy="validation"`, set a positive `validation_fraction`
and non-empty `validation_seeds`. SAGEflex evaluates update zero and later
validation boundaries on the same chronological episodes. Training continues
to the configured budget.

| Training algorithm | Default `selection_criterion` | Other supported criterion |
| --- | --- | --- |
| Standard, with fixed penalties | `"reward"` | `"constraint"` |
| Primal-dual (PRDL) | `"constraint"` | None |

- **Reward** maximizes mean validation episode return, including fixed
  constraint penalties. Each validation seed has equal weight.
- **Constraint** requires `feasibility_tolerance`. A checkpoint is feasible if
  the largest seed mean of total normalized violation is at most the tolerance.
  Feasible checkpoints rank first, by lower mean economic cost and then lower
  violation. Infeasible checkpoints rank by lower violation and then lower cost.

Exact ties keep the earlier checkpoint. The criterion only ranks policies.
It leaves rewards, gradients and multiplier updates unchanged. A feasible
validation score does not guarantee physical feasibility at each time step
or during training.

Test data remains inaccessible to training and model selection. Evaluation
opens it only after `selection.json` names the policy.

## Resume the same run

```shell
uv run sageflex train --resume results/runs/<run>
```

Resume validates source, resolved config, dataset, environment/layout,
algorithm, normalization, and checkpoint hashes before applying learner bytes.
The checkpoint includes optimizer/dual state, RNG state, counters, schedules,
and training-episode cursor. A policy file is not resumable. See
{doc}`reference/checkpoints`.

For large replay-buffer checkpoints, set `max_resume_checkpoints` to a positive
count; its default keeps all. See {doc}`reference/run-artifacts` for exactly
what can be removed and what is always retained.

## Algorithms

| Name | Actor/action-value input | Centralized training | Constraint method |
| --- | --- | --- | --- |
| `ippo` | local observation | no | fixed penalties |
| `mappo` | local actor | centralized critic | fixed penalties |
| `qmix` | local Q values | monotonic mixer with global observation | fixed penalties |
| `prdl-*` | corresponding base method | corresponding base method | projected dual ascent |
| `gradma` | local Gaussian policy | differentiable environment rollout | fixed penalties |
| `gradmap` | local Gaussian policy | cached-gradient proximal updates | fixed penalties |
| `prdl-gradma`, `prdl-gradmap` | as base method | as base method | projected dual ascent |

IPPO/MAPPO parameters are independent per agent unless
`agent_parameter_groups` explicitly assigns compatible agents the same label.
Batch compatibility follows observation/action signature and neural structure,
not device type. MAPPO additionally chooses
`joint_obs_plus_local` or `global_state_plus_local` for its critic. QMIX accepts
discrete actions only and owns replay, epsilon, target-network, and n-step
fields.

GradMA and GradMAP accept continuous actions only and differentiate the
environment's public physical-action transition. GradMA recomputes that action gradient
for every policy update. GradMAP computes that gradient once per learner update
and reuses it for several output-space proximal updates. Both retain independent
agent parameters in their current built-in form. Their `prdl-` identities add
projected dual ascent; the base identities use fixed constraint penalties. See
{doc}`reference/algorithms` for the equations, numerical evidence, and dynamic
failure checks.

`invalid_environment_gradient_fraction` counts rollouts with a non-finite
adjoint component before the solver replaces it with zero. This can affect
accuracy without discarding the rollout. `rejected_environment_gradient_fraction`
counts rows excluded after a failed forward solve or a non-finite action
gradient. Check the [gradient diagnostics](reproducibility/power-flow-solvers.md#skipped-environment-gradient-rows)
before interpreting the run. Training never switches solvers automatically.

Primal-dual optimization is a constraint-handling framework, not a formal
safety shield. Report held-out physical-unit violations and applicability,
not only the learned multipliers.

For the current five-feeder/case30 PRDL GradMAP example, start with
{doc}`reproducibility/joint-constraints`. It reports each constraint separately
and retains the small SOC residual; results cover one training seed and
validation, not a replicated cross-season benchmark.

For a smaller coupled IEEE13/case14 configuration with explicit cuDSS solvers,
see {doc}`reproducibility/coupled-gradmap`. It distinguishes fixed penalties
from dual learning rates and explains their constraint tradeoffs.

For three independently connected IEEE13 feeders with branch-specific
transmission current limits, use {doc}`reproducibility/multiple-feeders`.
It keeps voltage constraints and records separate feeder dispatch diagnostics.

A lower bill can come from leaving batteries depleted. Check terminal SOC and
temperature targets, network limits, and dispatch alongside cost. Device-local
clipping does not enforce network or terminal constraints. Example budgets and
small datasets demonstrate the workflow; they are not universally tuned baselines.

## Read the outputs

The terminal and `metrics.jsonl` separate initial compilation, training chunks,
and validation. A row's `wall_time_seconds` is the operation that produced that
row; cumulative timings are in `metadata.json`. JIT latency is expected on the
first compiled call. `end_to_end_training_seconds` covers the training loop,
including validation and publication, but excludes initial build and learner
compilation; see the exact {ref}`training-timing-fields` before comparing speeds.

Continue with:

- {doc}`evaluation` to evaluate, plot learning evidence, and inspect dispatch;
- {doc}`reference/run-artifacts` to audit provenance;
- {doc}`sweeps-and-tracking` to compare locked candidates or mirror metrics;
- {doc}`reproducibility/hardware-variation` before comparing GPU curves.
