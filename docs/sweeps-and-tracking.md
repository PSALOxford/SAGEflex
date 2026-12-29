# Sweeps and optional W&B tracking

SAGEflex schedules sweep runs locally in a deterministic order. Each
candidate/seed pair uses the same training workflow as `sageflex train` and
produces an ordinary run bundle. You can resume or evaluate each run separately.
The sweep directory stores the base `config.py`. Each candidate and final
fit has its own `config.py` with the actual parameter values and training
seed. Use the candidate file to repeat that experiment directly.

## A small validation-selected sweep

In a notebook, pass the edited object as `SweepSpec(base_config=config, ...)`
to tune it directly. `sageflex.sweep` takes a snapshot when the sweep starts.
Each candidate and final fit gets an independent copy. See the
[MAPPO example](tutorials/3_tuning_distnet_mappo.ipynb).
The runner reads the selection objective from the base config. Use the resolved
objective in the sweep report, not the unbound specification in the cell.

For a file-based search, save the [HEMS example](how-to/configure-experiment.md)
as `conf/ippo.py` and define a `SweepSpec` named `sweep` in `conf/sweeps/grid.py`.

```python
from sageflex.algorithm_tools.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../ippo.py",
    parameters={
        "algorithm.learning_rate": Grid((3e-4, 6e-4)),
    },
    train_seeds=(3, 7, 11),
    num_parallel_seeds=1,  # Use 2 to execute seeds (3, 7), then seed (11,).
    seed_aggregation="mean",
    candidate_count=2,
    sampler_seed=17,
    execution="sequential",
    final_fit_data="train_only",
    tie_break="candidate_id",
)
```

`num_parallel_seeds` defaults to `1`. A larger value uses `vmap` to train
independent seeds of one candidate together. It does not share network
parameters, optimizer state, replay buffers, or dual variables. It also does
not increase `num_parallel_envs`: that setting applies within each seed.
The last seed batch uses its actual size, without padding.

The runner keeps its Python update loop and applies `vmap` to one
`learner.update` call at a time. Data loading, validation, and file writes stay
outside that call. Seeds with the same episode schedule share profile inputs.
Final refits use the same seed batch limit; test evaluation starts only after
all selected seeds finish their final fit.

More parallel seeds require more device memory, especially for replay-based
algorithms. Benchmark the intended setting. A batched solver or learner error
is reported; SAGEflex does not silently retry with serial execution.

For custom learners that retain cuDSS network solver state: each factor state
belongs to its complete block-system batch. Do not slice or combine factor
tokens to change that layout. Recreate solver state with `initial_state()`
for a new layout, while preserving the physical state. Built-in learners
reset network solver state at each rollout.

Import local modules from the project root in both configs and sweep files.
For example, use `from conf.settings import RATE` in `conf/train.py` and in
`conf/sweeps/grid.py`. Keep the template's `__init__.py` files.

The file path `base_config_path` is relative to the sweep file. Keep the sweep,
base config, data, child runs and final refits in the same SAGEflex project.
Each nested project owns its own `data/`, `uv.lock` and `results/runs/`.

Set `selection_criterion` on the base training config. All sweep candidates
use the same [validation ranking](training.md#select-a-policy-without-test-leakage)
and tolerance. Standard algorithms default to `"reward"`. To rank a standard
algorithm by feasibility and cost, set `selection_criterion="constraint"`
and `feasibility_tolerance` on that config. PRDL uses this criterion by default
and requires it for validation.

Parameter names are exact dotted config paths. The loader removes the optional
`algorithm.` prefix before applying an override. Nested config dictionaries use
paths such as `constraint_penalties.soc_step`. Use a zero-based index for
each list in a path, for example `agent_configs.0.devices.0.capacity`.
Do not declare both `learning_rate` and `algorithm.learning_rate`: they name the
same field. The sweep also rejects overrides of runner-owned fields, including
training/evaluation/data-order seeds,
dataset and split protocol (`validation_fraction`, `hours`, `dt`, the
derived `episode_length`, and `data_path`), run/tracking/storage/debug controls,
and checkpoint or
validation cadence. `profile_assignments.assignment.<owner>.<group>` and
`profile_assignments.assignment_seed` remain valid scientific parameters because they
change static source assignment without changing the parent's portable source
data or split IDs. Every value in a grid spec is `Grid`, and
`candidate_count` must equal the Cartesian product size.

The base config fixes the training dataset and the positive `validation_fraction`
for every candidate.
The sweep records the base scientific config, source identity, dataset identity,
and chronological split IDs. Each child also saves its own run bundle.
Keep source files and datasets unchanged during the sweep.

For random search, use `Choice`, `Uniform`, `LogUniform`, or `IntUniform` for
every parameter and set the number of sampled candidates explicitly. Grid and
random distributions are not mixed in one spec. The recorded sampler seed and
complete RNG state make candidate generation reproducible.
Repeated random candidates with identical overrides and training seed share
one execution in both sequential and multi-GPU modes. This also applies to
custom child callbacks. Each candidate retains its own selection record.
Multi-GPU workers never write concurrently to the same run directory.
The compilation report counts each distinct run only once.

[Tutorial 3](tutorials/3_tuning_distnet_mappo.ipynb) shows a MAPPO sweep.
The separate HEMS example below tunes IPPO. Its full GPU mode compares three
learning rates across three training seeds, with 1000 updates per run. It then
refits the selected configuration. `SAGEFLEX_TUTORIAL_MODE=ci` reduces this to
two candidates and one update to check execution only. Run these commands
from the repository root. The first command prepares and verifies eight days
of default profiles in `data/hems`. This smoke example reuses those profiles
for an in-sample check. Supply a separate dataset for held-out results.

```bash
uv run python ci/prepare_verified_data.py docs/tutorials/examples/ippo_validation_tutorial.py
uv run sageflex sweep docs/tutorials/examples/ippo_validation_sweep.py --test-data-path hems
```

The final line prints the sweep directory. To choose a name under
`results/runs/`, run

```bash
uv run sageflex sweep docs/tutorials/examples/ippo_validation_sweep.py --test-data-path hems \
  --name ippo-validation-tutorial
```

Use a new output directory for each sweep. A sweep does not repair or resume
partial output. An exception stops execution. Completed child runs remain
available for evaluation or explicit checkpoint resume with `sageflex train`.

## Validation discipline

Sweep child configs must declare `selection_strategy="validation"`, a positive
`validation_fraction`, and non-empty `validation_seeds`. Each validation boundary
records one metric row per validation seed in `metrics.jsonl`. Every seed uses
the same chronological timeline and changes only the environment RNG.
For each training seed, validation averages returns or costs over validation
seeds and uses the largest seed-mean violation for feasibility.

Across training seeds, the sweep applies the declared mean or median to
return or cost. Reward selection maximizes this aggregate return. Constraint
selection requires every training seed to pass the tolerance for a candidate
to count as feasible. It ranks feasible candidates by cost then worst violation,
and infeasible ones by worst violation then cost. Exact ties use candidate ID.
All declared training seeds must finish. There is no pruning callback or failed
seed recovery. The runner propagates errors instead of changing the experiment.

Training and validation use the base configuration's `data_path`.
The controller locks `selection.json` before opening the test dataset
specified by `--test-data-path` or `sageflex.sweep(spec, test_data_path="winter")`.
It trains a fresh policy for each seed. The default `final_fit_data="train_only"`
keeps the original training and validation episodes.

To retrain on the whole training package, set
`final_fit_data="train_plus_validation"` in `SweepSpec`. The final fit uses
both sets of episodes, refits normalization and selects the final policy
without further validation.

All selected-seed final fits must finish before the controller opens any test
episode. It then evaluates each final run without using test performance to
alter the already locked candidate.

Each run's `dataset.json` records the episodes used for the final fit.
Resume reuses those IDs. Evaluation reads the episodes in the specified
`test_data_path` and uses the fitted normalization.

In Python, `selection.test` reports the mean and population standard deviation
of the per-run mean costs across training seeds. Each entry in
`selection.test.by_seed` is a full `EvaluationResult`, just like the return
value of `sageflex.evaluate()`. The key is the **training seed**.
Within each result, `per_seed` groups episodes by **evaluation seed**.

```python
selection = sageflex.sweep(spec, test_data_path="winter")
print(selection.test.economic_cost_mean, selection.test.economic_cost_std)
for training_seed, evaluation in selection.test.by_seed.items():
    print(training_seed, evaluation.aggregate.economic_cost_mean)
    for trial in evaluation.per_seed:
        print(trial.seed, len(trial.episodes))
```

`final_evaluations.json` records the same cost summary and links to each run's
evaluation report. With `final_evaluation=False`, the sweep stops after
validation and `selection.test` is `None`. The equivalent CLI command is

```bash
sageflex sweep docs/tutorials/examples/ippo_validation_sweep.py \
  --name ippo-validation-selection-only \
  --no-final-evaluation
```

## Sweep artifacts

One sweep directory contains:

```text
results/runs/<sweep>/
  sweep.json                 exact spec, base-config hash, source and sampler state
  candidates.jsonl          cross-seed summaries and selected flag
  child_runs.jsonl          completed children and GPU assignment
  selection.json            locked validation choice and final status
  final_evaluations.json    final-fit test reports and aggregate, when requested
  compilation_groups.json  compile and steady timings grouped by JAX structure
  runs/                      validation-stage ordinary run bundles
  final_runs/                fresh final-fit ordinary run bundles
```

Individual training runs support explicit checkpoint resume, even though the
sweep itself cannot be resumed.

Every completed child records a compilation signature derived from algorithm,
environment, exact shapes, structural hyperparameters, backend, accelerator
kind, JAX/JAXLIB versions, x64 and precision settings, PRNG implementation, and
platform runtime. A physical device ID is deliberately excluded, so identical
GPUs remain one timing group. Different hardware or compiler runtimes use
separate timing groups, but can contribute seeds to the same candidate when
their scientific configuration matches. The report groups compile time separately from steady training
time so a sweep does not hide recompilation behind a single throughput number.

For seed batching, `seed_batch_sizes` records the actual execution sizes.
Shared learner and compilation time is allocated equally to participating seeds.
`seed_executions` records each shared execution once, with its run directories
and elapsed time. Do not sum per-run end-to-end times when
`end_to_end_time_scope` is `shared_seed_execution`: those intervals overlap.
Startup diagnostics are included in `compile_seconds`; they are not extra
training updates. Whole-process wall time also includes data and run setup.

## One process per GPU

For local multi-GPU execution, change only the resource fields:

```python
sweep = SweepSpec(
    # ...the same scientific fields...
    execution="one-process-per-gpu",
    gpu_devices=(0, 1),
)
```

SAGEflex starts one spawned worker process per listed GPU, sets that process's
`CUDA_VISIBLE_DEVICES` before it imports JAX, and assigns distinct
seed batches round-robin. With `num_parallel_seeds=1`, each batch is one seed.
Each worker runs one batch at a time, avoiding several independent
JAX clients competing for one device. The completed run metadata must report a
GPU backend and exactly one visible JAX device; a CPU fallback or lost physical
assignment fails the child. `execution="sequential"` requires an empty GPU list
and also works on CPU.

This runs research experiments on one machine. It is not a cluster scheduler.

## Local-first tracking modes

Tracking is configured on an ordinary experiment config:

```python
config = dict(
    # ...scientific experiment fields...
    tracking_mode="disabled",
    tracking_entity=None,
    tracking_project="sageflex",
)
```

For local W&B-format capture without credentials, change both fields
explicitly:

```python
tracking_mode = "offline"
tracking_entity = "local-research"
```

The modes have exact meanings:

- `disabled` is the default, never imports W&B, and retains every required
  artifact locally;
- `offline` writes a W&B mirror inside the run directory without credentials;
- `online` requires the W&B dependency and `WANDB_API_KEY` or an existing
  `wandb login` session.

Online tracking requires an explicit `tracking_entity` user or organization.
Together, `tracking_entity`, `tracking_project` and the stable local tracking
ID identify the remote run. SAGEflex allocates this ID once and records it in
the run directory. Offline capture can leave `tracking_entity=None` and needs
no credentials.

Install the optional dependency only when needed:

```bash
uv sync --extra tracking
```

Both offline and online modes mirror only resolved config, local run/sweep IDs,
chunk-level training scalars, validation/test summaries, and small artifact
metadata. Datasets, checkpoints, source trees/patches, and figures are not
uploaded by default. `tracking.json` records this policy and
`tracking-events.jsonl` records the local mirror events before each SDK call.

Training and in-training validation use a custom **`training_step`** axis,
measured in completed learner updates. W&B's internal history step instead
advances with each log write. Keeping these separate prevents metadata,
resumed training, or delayed validation from discarding records as out of order.
Test summaries append to history with their own namespaced `training_step` scalar.
The authoritative step remains in the local metrics, evaluation report, and
`tracking-events.jsonl`. Older W&B history is not backfilled with the new axis;
use local artifacts for complete curves spanning that change.

Local scientific records are written before their tracking summaries.
SAGEflex calls the W&B SDK directly. SDK errors propagate; SAGEflex does not
queue or replay failed online calls. W&B manages its own background transport.
Resuming a checkpoint does not backfill earlier validation events. Saved local
metrics and selection records remain available even if remote logging failed.
Missing dependencies, online credentials, or a failure to
initialize the requested tracker fail explicitly; the mode never silently changes.

## Offline W&B files

Offline tracking writes W&B files below the run's `wandb/` directory.
`tracking.json` lists the segment paths. Use W&B's own upload tools if you
want to publish them. SAGEflex does not manage uploads, retries, or upload
acknowledgements. Training, resume, and evaluation can create separate segments
for the same run ID. Check that ID when uploading multiple segments.

Each fresh local run directory receives its own opaque tracking run ID, even
when another run has the same scientific identity, resolved configuration, and
seeds. Reopening, resuming, or evaluating that directory reuses the ID recorded
in its `tracking.json`. Scientific identity remains in the authoritative run
bundle fingerprints; it is not used as the remote W&B run ID.

W&B is a view and transport for small summaries. It is never the source of
truth for candidate generation, validation selection, checkpoints, or
reconstruction. Fixed-penalty runs send `episode_return_mean` at logged
training boundaries. Enable smoothing on that line in the W&B UI to display
a rolling-window mean.

Each validation boundary sends three summary metrics. Reward selection sends
return, cost and mean normalized violation. Constraint selection sends cost,
worst-seed normalized violation and feasibility. Complete per-seed constraint and solver
diagnostics remain in the local `metrics.jsonl`.

Built-in RL training mirrors keep the outcome curves small while retaining the
PPO signals needed to debug learning. IPPO sends episode return, cost, and total
normalized violation; primal-dual MARL sends cost and total normalized
violation. Both also send actor loss, critic loss, entropy, approximate KL, and
the fraction of samples outside the PPO clipping interval. Continuous policies
add mean policy standard deviation. The less actionable mean importance ratio,
per-constraint violations, and dual multipliers remain in local
`metrics.jsonl`. W&B's separate automatic system telemetry remains enabled for
GPU, memory, and performance diagnosis.
