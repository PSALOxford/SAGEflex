# Run artifact format

A run directory is the authoritative record of one experiment. Remote tracking
is optional and never replaces it. Current bundles and evaluation reports use
version `1.1.0`; metric, checkpoint and policy formats use `1.0.0`.

:::{warning}
Evaluate or resume only runs you trust. Loading `config.py` executes Python code. File hashes detect changes to a recorded run but
do not establish who created it.
:::

## Layout

```text
results/runs/<timestamp>_<name>/
├── config.py                    # final training inputs
├── resolved_config.json
├── metadata.json
├── dataset.json
├── source.json
├── source.patch                 # present only when needed
├── arrays/                      # large ordered metadata; NPY or JSONL.gz
├── metrics.jsonl
├── selection.json
├── tracking.json
├── checkpoints/resume_<step>.msgpack
├── checkpoints/arrays/          # large normalization arrays, when present
├── policies/<selected-or-final>.msgpack
├── evaluation.json
└── evaluations/<evaluation-id>.json
```

Evaluation and figure files appear only after those operations run. A dirty
source tree may make `source.patch` non-empty; this is evidence, not an error.
Run creation writes directly into this directory. A failed or interrupted
creation may leave partial files; SAGEflex does not repair them automatically.

`metrics.jsonl` uses ordinary JSONL reads and appends. Partial records left by
an interrupted write are not repaired automatically. Explicit checkpoint resume
removes complete records whose update exceeds the checkpoint update.

Resume checkpoints contain full learner state; off-policy replay buffers can
make them large. `max_resume_checkpoints=None` keeps every checkpoint. Set a
positive count, for example `max_resume_checkpoints=2`, to keep only the newest
two `checkpoints/resume_<step>.msgpack` files after each successful atomic save.
Removed resume points cannot be recovered from the run. This never prunes
`policies/`, selection evidence, metrics, or unrelated files. The latest retained
checkpoint still supports resume; policy artifacts alone do not.

## Meaning

`config.py`
: The Python configuration used for this run, including defaults, notebook
  edits, sweep overrides and the training seed. Evaluation and resume check
  its hash against `metadata.json` before loading it. To run a variant, load
  the file with `sageflex.load_config`, edit the returned object and call
  `sageflex.train`. Keep the project modules that the configuration imports.
  When training starts from a file, `metadata.json` also records the original
  text under `details.source_config_text` for provenance.

`resolved_config.json`
: The machine-readable configuration, including derived values such as
  `episode_length`. SAGEflex uses it to compare runs and calculate the
  scientific fingerprint. Output paths and other operational settings are
  excluded from that fingerprint.
  Configured NumPy/JAX array parameters use an `array` record with `dtype`,
  `shape`, and `values` (separate `real`/`imag` values for complex arrays).
  JAX weakly typed arrays also record `weak_type: true`. Values must be finite;
  array shape, dtype, and contents contribute to configuration identity.
  This readable record supports comparisons and fingerprinting. For example,
  it records an algorithm by name and represents tuples as JSON lists.

Large built-in numeric arrays (at least 2,048 elements) use an
`__sageflex_artifact__` descriptor: relative `path`, `encoding`, `dtype`, `shape`
and SHA-256 of the contiguous array bytes. The NPY payload is lossless and
loads with `numpy.load(path, allow_pickle=False)`. Small or special-dtype
arrays retain the explicit JSON representation above.

Long ordered sequences, such as `agent_configs`, use one canonical JSON
record per line in a compressed `.jsonl.gz` file. Their descriptors record
the count and hash of the uncompressed lines. Device order, ownership,
capacity and parameters are retained, not aggregated. Read these records
with `gzip.open(path, 'rt')` and `json.loads(line)`.

Run identity includes these descriptors, not machine-local paths. Opening a
bundle verifies payload contents. Copy the entire run directory when moving
an experiment. A standalone checkpoint with large normalization arrays also
needs its sibling `arrays/` directory; loading checks these files before
deserializing learner state. Resume reconstruction still uses the saved
configuration and verified provider.

`metadata.json`
: Run identity; environment shapes; seeds; normalization; Python, JAX, backend,
  package and hardware details; declared network boundary/solver dtypes; the
  effective process-level JAX x64 state; numerical runtime variables; format
  versions; and timing/lifecycle details. `environment_parameters` records the
  selected distribution representation and derivative, both network linear
  solvers, and the transmission convergence tolerance/maximum update budget.
  Transmission uses only its implicit converged-root derivative. When present,
  CUDA 13 JAX packages and SpineAX versions are
  recorded under accelerator packages. Supported `PF_NR_*` solver overrides
  and `SPINEAX_FACTOR_CACHE` are captured by name and value; arbitrary process
  environment variables remain excluded because they may contain secrets.
  `details.data_assignments` retains the provider's assignment description;
  custom providers may store a compact mapping manifest instead of every target.
  `dataset.profile_mapping` records the effective mapping's shapes, dtypes and
  content hashes for compatibility. The saved config reconstructs the arrays.
  The training
  console shows only the first five targets per profile group.

`dataset.json`
: Portable dataset identity, split membership, manifest and profile-plan
  provenance. Machine-local relocation is kept separate from content identity.

`source.json` and `source.patch`
: Git/source provenance and the local difference needed to explain the run.
  The source record identifies the package, algorithm, environment and
  device implementations by name and hash. A checkout also records its Git
  revision and tracked changes to the library and dependency files. Installed
  packages use the package version and content digest. SAGEflex compares
  execution content independently of installation paths. The project loader
  records imported modules by relative path and hash. The original config
  file may include setup code that the saved effective config no longer needs.
  See [source compatibility](compatibility.md) for evaluation and resume.
  Keep a matching copy of your project. SAGEflex records references to
  custom code and marks external source requirements in
  `source.non_reconstructable_reasons`.

`metrics.jsonl`
: Complete metric records. Each row states its step, split/event,
  values, and operation wall time. Evaluation rows use the latest recorded
  training step, including when a failed run has no final metadata yet. This
  is the run's recorded progress, not the selected policy's update; the latter
  remains in `selection.json`.

`selection.json`
: The validation or final-selection rule, score, update, and exact policy
  artifact. Validation records `selection_criterion` and the evidence used to
  rank policies. Final selection records a null criterion and score because
  it makes no comparison. New runs bind the selected policy to the run
  identity and its SHA-256 digest. Validation keeps the hashes of earlier best policies so
  that resume from an earlier checkpoint can verify the weights it selects.
  Evaluation checks the weight file against its digest. A cost plot can
  match recorded results to the selection without reopening the weights.
  Test scores never determine policy selection.

`tracking.json`
: Local execution identity and optional W&B mirror state, including offline
  segment paths. Upload status is managed by W&B, not SAGEflex.

`evaluation.json`
: Pointer/summary for the latest evaluation. The immutable report under
  `evaluations/` binds run identity, policy hash, protocol, seeds, episode
  membership, per-seed results, aggregate KPIs, and elapsed time. Its `runtime`
  includes the source record for this evaluation. `protocol_id`
  hashes the scientific protocol; `evaluation_id` hashes the complete report
  except its own ID and recursive `wall_time_seconds` fields. Different backend
  results coexist without overwriting evidence; exact numerical repetitions on
  the same runtime reuse the report. Version 1.0 protocol-addressed reports
  remain readable and are never rewritten automatically.

(training-timing-fields)=
## Training timing fields

`metadata.json.details` keeps these seconds separate:

| Field | Scope |
| --- | --- |
| `compile_seconds` | Initial learner warm-up/compilation, not environment or dataset construction |
| `learner_seconds` (`steady_seconds`) | Training chunks: batch retrieval/transfer, updates, metric synchronization, and optional episode-batch record writes |
| `validation_seconds_including_compile` | Validation calls, including their first compilation |
| `runner_seconds` | Remaining timed work, including checkpoint/metric/tracking and final-policy publication |
| `end_to_end_training_seconds` | Learner + validation + runner time; **excludes** initial build and learner compilation, final metadata writing, and tracker shutdown |

Loop timings accumulate across resume segments; `compile_seconds` records the
run's initial compilation, not the sum of every resume compilation
(`last_resume_compile_seconds` records the latest one). For full
user-observed latency, time the complete training call or CLI command separately.
Evaluation and plotting are separate operations, not part of training time.

## Inspect and compare

Use ordinary text tools for JSON/JSONL and keep comparisons protocol-aligned:

```shell
jq . results/runs/<run>/metadata.json
jq . results/runs/<run>/selection.json
head -n 2 results/runs/<run>/metrics.jsonl
```

For scientific comparisons, match source identity, dataset identity, split,
selection strategy, evaluation mode, seed set, hardware/backend, and metric
definition. A visually similar W&B curve is not sufficient provenance.
