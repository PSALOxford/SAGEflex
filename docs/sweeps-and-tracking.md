# Sweeps and optional W&B tracking

SAGEflex schedules sweep runs locally in a deterministic order. Each
candidate/seed pair uses the same training workflow as `sageflex train` and
produces an ordinary run bundle. You can resume or evaluate each run separately.
The sweep directory records scheduling and selection. The local run directories
remain the experiment records.

## A small validation-selected sweep

A sweep file defines exactly one `SweepSpec` named `sweep`:

```python
# conf/sweeps/hems/my_ippo_sweep.py
from sageflex.experiments.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../../hems/ippo_validation_tutorial.py",
    parameters={
        "algorithm.learning_rate": Grid((3e-4, 6e-4)),
    },
    train_seeds=(3, 7, 11),
    num_parallel_seeds=1,  # Use 2 to execute seeds (3, 7), then seed (11,).
    seed_aggregation="mean",
    min_successful_seeds=3,
    candidate_count=2,
    sampler_seed=17,
    execution="sequential",
    final_fit_data="train_only",
    failed_seed_treatment="exclude",
    pruned_seed_treatment="exclude",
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
Resumed seeds keep their own checkpoints and cursors, including different progress.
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

Sweep files can import sibling Python modules, just like experiment configs.
Local module names are isolated between projects; `base_config_path` is resolved
relative to the sweep file, not the working directory.
Selection runs and final refits retain the base config's resolved data directory,
even when `--output` places the generated configs in a different checkout.

The sweep selection rule and feasibility tolerance are derived from the base
config's algorithm. Soft algorithms maximize validation return. Hard
primal-dual algorithms use the base config's `feasibility_tolerance`, require
all successful seed runs to be feasible, and then minimize cost; when none is
feasible they minimize worst violation first.

Parameter names are exact dotted config paths. The loader removes the optional
`algorithm.` prefix before applying an override. Nested config dictionaries use
paths such as `constraint_penalties.soc_step`. Unknown paths cause an error.
Do not declare both `learning_rate` and `algorithm.learning_rate`: they name the
same field. The sweep also rejects overrides of runner-owned fields, including
training/evaluation/data-order seeds,
dataset and split protocol (`test_fraction`, `validation_fraction`, `hours`, `dt`, the
derived `episode_length`, and `data_path`), run/tracking/storage/debug controls,
and checkpoint or
validation cadence. `profile_assignments.assignment.<owner>.<group>` and
`profile_assignments.assignment_seed` remain valid scientific parameters because they
change static source assignment without changing the parent's portable source
data or split IDs. Every value in a grid spec is `Grid`, and
`candidate_count` must equal the Cartesian product size.

The base config fixes the dataset, chronological split proportions, and a positive
`validation_fraction`; those are experiment protocol rather than hyperparameters.
Before the first child starts, the parent locks the resolved non-swept
scientific config, recursively captured config-local source, portable dataset
content identity, and explicit train/validation/test episode IDs. Resume
recomputes this context before scheduling, so source, data, or non-sweep config
drift cannot mix children inside one sweep.

For random search, use `Choice`, `Uniform`, `LogUniform`, or `IntUniform` for
every parameter and set the number of sampled candidates explicitly. Grid and
random distributions are not mixed in one spec. The recorded sampler seed and
complete RNG state make candidate generation reproducible.
Repeated random candidates with identical overrides and training seed share
one execution in both sequential and multi-GPU modes. This also applies to
custom child callbacks. Each candidate retains its own selection record.
Multi-GPU workers never write concurrently to the same run directory.
The compilation report counts each distinct run only once.

The executable tutorial is
`conf/sweeps/hems/ippo_validation_tutorial.py`; {doc}`tutorials/08_validation_sweep`
walks through every resulting artifact. Its full GPU mode compares three
learning rates across three training seeds, with 1000 updates per run. It then
refits the selected configuration. `SAGEFLEX_TUTORIAL_MODE=ci` reduces this to
two candidates and one update to check execution only. Run it with:

```bash
sageflex sweep conf/sweeps/hems/ippo_validation_tutorial.py
```

The final line prints the sweep directory. Supply an explicit path when the
directory needs a stable name:

```bash
sageflex sweep conf/sweeps/hems/ippo_validation_tutorial.py \
  --output sweeps/ippo-validation-tutorial
```

Reuse the exact same spec and output path to resume. Every candidate/seed owns
a deterministic run directory. A completed directory is opened and verified
instead of being trained again, including when a process stopped after run
publication but before the parent journal update. An interrupted published run
resumes from its exact checkpoint; failed attempts remain explicit in the
parent journal. A controller file lock prevents two processes from mutating one
sweep concurrently:

```bash
sageflex sweep conf/sweeps/hems/ippo_validation_tutorial.py \
  --output sweeps/ippo-validation-tutorial
```

## Validation discipline

Sweep child configs must declare `selection_strategy="validation"`, a positive
`validation_fraction`, and non-empty `validation_seeds`. Each validation boundary
records one metric row per validation seed in `metrics.jsonl`; `selection.json`
names that complete seed set and the mode-specific evidence. Every validation
seed reuses the same chronological validation timeline and changes only the
environment RNG. Soft selection averages returns; hard selection averages cost
but uses the worst seed violation for feasibility. Across training seeds,
SAGEflex applies the sweep's declared mean or median to return/cost, preserves
worst-seed hard feasibility, requires
`min_successful_seeds`, and breaks exact score ties by stable candidate ID.
Failed and intentionally pruned seeds are listed separately and excluded from
the aggregate; a candidate remains eligible only when its successful count
reaches the declared minimum. The initial contract fixes these rules as
`failed_seed_treatment="exclude"`, `pruned_seed_treatment="exclude"`, and
`tie_break="candidate_id"` so they are part of the sweep identity rather than
hidden controller behavior. A custom child runner may raise
`PrunedChildRun("reason")` to write an explicit terminal `pruned` record. The
built-in runner does not invent an automatic early-stopping rule.

The controller writes and locks `selection.json` before any selected test split
is opened. It then creates a fresh final-fit run for every declared training
seed. The default `final_fit_data="train_only"` retains the locked training,
validation, and test membership, so policy selection remains validation-only.
A benchmark that explicitly declares
`final_fit_data="train_plus_validation"` instead merges the original training
and validation IDs into one training split, uses an empty validation split,
records `selection_strategy="final"`, `validation_fraction=0`, and empty validation
seeds, then refits normalization on the enlarged training set. In both modes
the locked IDs—not a new proportional split—are
authoritative, and the test IDs remain unchanged.

All selected-seed final fits must finish before the controller opens any test
episode. It then evaluates each final run without using test performance to
alter the already locked candidate.

The exact final-fit membership is stored in each run's `dataset.json`. Resume
and evaluation inject those recorded IDs into the provider instead of sampling
the proportions again.

`final_evaluations.json` records every final-fit run and report plus the
cross-run mean and population standard deviation of economic cost. These are
new ordinary run bundles under `final_runs/`; validation-stage child policies
are never reported as the final test result. To stop after locking validation
selection, without final fitting or test access, use:

```bash
sageflex sweep conf/sweeps/hems/ippo_validation_tutorial.py \
  --output sweeps/ippo-validation-selection-only \
  --no-final-evaluation
```

This does not silently use test performance to change the selected candidate.

## Sweep artifacts

One sweep directory contains:

```text
sweeps/<sweep>/
  sweep.json                 exact spec, base-config hash, source and sampler state
  candidates.jsonl          cross-seed summaries and selected flag
  child_runs.jsonl          completed/failed/pruned children and GPU assignment
  selection.json            locked validation choice and final status
  final_evaluations.json    final-fit test reports and aggregate, when requested
  compilation_groups.json  compile and steady timings grouped by JAX structure
  configs/                   deterministic validation-stage config sources
  runs/                      validation-stage ordinary run bundles
  final_configs/             selected final-fit config sources
  final_runs/                fresh final-fit ordinary run bundles
```

Append-only child records keep complete lines readable after interruption.
Resume validates the exact sweep spec, base config, recursively captured source
context, parent resolved-intent fingerprint, portable dataset and explicit
splits, child run identities, per-candidate resolved config fingerprints,
validation objective, and locked selection. Changing scientific intent
requires a new sweep directory.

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

Both enabled modes require an explicit `tracking_entity` user or organization.
Together, `tracking_entity`, `tracking_project`, and the per-run stable local
tracking ID define the remote identity. SAGEflex allocates that opaque ID once,
records it in the run directory, and supplies it again on resume and sync
instead of depending on a machine's current default account. Offline capture
still needs no credentials.

Install the optional dependency only when needed:

```bash
uv sync --extra tracking
```

Both offline and online modes mirror only resolved config, local run/sweep IDs,
chunk-level training scalars, validation/test summaries, and small artifact
metadata. Datasets, checkpoints, source trees/patches, and figures are not
uploaded by default. `tracking.json` records this policy and
`tracking-events.jsonl` records the local mirror events. The same state file
stores an ordered `pending_mirrors` list containing only small W&B log calls
(payload plus explicit step, or `null` when the call had no step) and finish
calls that still require replay.

Training and in-training validation use a custom **`training_step`** axis,
measured in completed learner updates. W&B's internal history step instead
advances with each log write. Keeping these separate prevents metadata,
resumed training, or delayed validation from discarding records as out of order.
Queued calls retain their original update number and use the same axis on replay.
Test summaries append to history with their own namespaced `training_step` scalar.
The authoritative step remains in the local metrics, evaluation report, and
`tracking-events.jsonl`. Older W&B history is not backfilled with the new axis;
use local artifacts for complete curves spanning that change.

At each established tracking boundary, the authoritative local metric, checkpoint,
or artifact publication occurs first. The intended mirror call is then written
ahead to `pending_mirrors` before the optional tracking event and W&B call, and
is acknowledged locally only after the SDK call returns. A synchronous SDK
failure warns without rewriting the scientific artifact, while a process
interruption inside that call leaves it recoverable. W&B remains responsible
for retrying failures inside its own background service after an SDK call has
returned. All later mirror calls queue behind pending work so their event order
cannot change. Finishing the tracker still closes its current SDK session;
the queued finish remains after the pending logs for replay. Failed tracker
setup and replay also attempt to close their session, so later experiments or
sync attempts in the same process are not blocked by a stale active run.
Missing dependencies, online credentials, or a failure to
initialize the requested tracker fail explicitly; the mode never silently changes.

## Optional authenticated W&B sync

The commands in this section send experiment summaries to an external service.
They are not part of normal credential-free CI. Run them explicitly from an
authenticated account when the selected experiment is intended to be mirrored.

After an offline run completes, authenticate and synchronize it:

```bash
wandb login
sageflex sync runs/<run> --wandb
```

Training, resume, and later evaluation may create several W&B offline segments
for the same authoritative local run. `tracking.json` records every segment and
which segments have already synced. The command uploads only pending segments,
creates the first remote run once, appends later segments to that same run,
then resumes that exact remote run to replay any ordered `pending_mirrors`.
Segment and mirror-call acknowledgements are published atomically after each
successful operation. The pending flag clears only when both collections are
complete. Repeating the command returns the recorded remote ID instead of
creating a duplicate remote run or uploading work that already has a local
acknowledgement. If a process dies after W&B accepts an operation but before
that acknowledgement is persisted, the operation is deliberately replayed at
least once against the same remote run. SAGEflex does not guarantee
exactly-once delivery across the local filesystem and W&B.

Each fresh local run directory receives its own opaque tracking run ID, even
when another run has the same scientific identity, resolved configuration, and
seeds. Reopening, resuming, or evaluating that directory reuses the ID recorded
in its `tracking.json`. Scientific identity remains in the authoritative run
bundle fingerprints; it is not used as the remote W&B run ID.

An online run can also become pending if a remote log or finish call fails.
After credentials or connectivity recover, use the same command. It resumes
the recorded remote run ID with no offline-segment upload, replays payloads at
their original steps in order, and finishes that resumed run. A replay failure
leaves the failed call and every later call pending for the next invocation.

The same command on a sweep directory finds every unique completed
validation-stage and final-fit offline run without repeating locally
acknowledged work, and writes
`wandb-sync.json`:

```bash
sageflex sync sweeps/<sweep> --wandb
```

W&B is a view and transport for small summaries. It is never the source of
truth for candidate generation, validation selection, checkpoints, or
reconstruction. Formal soft-RL runs use complete episodes and send one
`episode_return_mean` scalar at each logged training boundary with no return
standard deviation; enable smoothing on that line in the W&B UI to display a
rolling-window mean.

Each validation boundary mirrors one three-scalar aggregate only. Soft RL sends
return, cost, and mean normalized violation; hard RL sends cost, worst-seed
normalized violation, and feasibility. Complete per-seed constraint and solver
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
