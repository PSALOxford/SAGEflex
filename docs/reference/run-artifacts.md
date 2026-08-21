# Run artifact format

A run directory is the authoritative record of one experiment. Remote tracking
is optional and never replaces it. Current bundle, metric, checkpoint, and
policy formats are version `1.0.0`.

:::{warning}
Evaluate or resume only a trusted run directory. Its copied `config.py` and
captured project-local source are executable Python, not inert metadata.
Inspect their origin before running a SAGEflex command against the bundle.
:::

## Layout

```text
runs/<timestamp>_<name>/
├── config.py
├── resolved_config.json
├── metadata.json
├── dataset.json
├── source.json
├── source.patch                 # present only when needed
├── metrics.jsonl
├── selection.json
├── tracking.json
├── checkpoints/resume_<step>.msgpack
├── policies/<selected-or-final>.msgpack
├── evaluation.json
└── evaluations/<evaluation-id>.json
```

Evaluation and figure files appear only after those operations run. A dirty
source tree may make `source.patch` non-empty; this is evidence, not an error.

## Meaning

`config.py`
: Exact authored config copied into the run.

`resolved_config.json`
: Validated algorithm-specific values, including derived fields.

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

`dataset.json`
: Portable dataset identity, split membership, manifest and profile-plan
  provenance. Machine-local relocation is kept separate from content identity.

`source.json` and `source.patch`
: Git/source fingerprint and the exact local difference needed to explain the
  run. Evaluation rejects incompatible current source rather than silently
  reconstructing different code.

`metrics.jsonl`
: Complete append-only metric records. Each row states its step, split/event,
  values, and operation wall time.

`selection.json`
: The validation or final-selection rule, score, update, and exact policy
  artifact. A lower economic cost is better; selection is never made from test
  results.

`tracking.json`
: Local execution identity and optional W&B mirror state. It may record pending
  synchronization without weakening the completed local run.

`evaluation.json`
: Pointer/summary for the latest evaluation. The immutable report under
  `evaluations/` binds run identity, policy hash, protocol, seeds, episode
  membership, per-seed results, aggregate KPIs, and elapsed time.

## Inspect and compare

Use ordinary text tools for JSON/JSONL and keep comparisons protocol-aligned:

```shell
jq . runs/<run>/metadata.json
jq . runs/<run>/selection.json
head -n 2 runs/<run>/metrics.jsonl
```

For scientific comparisons, match source identity, dataset identity, split,
selection strategy, evaluation mode, seed set, hardware/backend, and metric
definition. A visually similar W&B curve is not sufficient provenance.
