# Data Validation

This page describes the validation modes used by `src/train.py` and `src/test.py`.

## Modes

`none` is a `src/train.py` / `src/test.py` runner option. The standalone validator CLI only exposes the `basic` and `full` paths.
If `--episode-provider grain` is selected, the runner forces validation to `none`
because raw CSV validation no longer applies.

### `none`

- Skips raw CSV timeseries validation.
- For `inmemory` runs, still requires `manifest.json` to exist and parse so the runner can read `episode_length`.
- For `grain` runs, the runner skips raw CSV validation entirely and relies on the artifact manifest when the Grain provider is constructed.

### `basic`

- Default mode.
- Runs the fast validation path on the raw CSV dataset.
- Checks:
  - manifest schema
  - required files
  - required signal mappings and canonical columns
  - device count and device-set consistency across required signals
  - numeric dtype coercion plus NaN / infinite / negative checks where relevant
  - vectorized time parsing and axis checks
  - monotonicity and overlap / episode coverage checks
- Does not run per-row JSON Schema validation.

In other words, `basic` covers the dataset shape and core data-quality checks that can be expressed as columnar operations. It does not inspect each row against the per-signal JSON Schema.

### `full`

- Runs everything in `basic`.
- Adds the slow row-by-row JSON Schema scan for each required signal.
- Intended for dataset QA, debugging, and schema enforcement.

`full` is the same as `basic` for manifest, file, mapping, device, numeric, and time checks. The only added work is the row-by-row schema validation pass.

## What Each Mode Does Not Cover

- None of the modes validate training checkpoints or runtime model artifacts.
- None of the modes replace provider-specific checks such as `GrainEpisodeProvider` loading its artifact manifest.
- `basic` and `full` validate the raw CSV dataset. They do not validate the artifact-backed training store.

## Grain Provider Note

`--validation basic` is only meaningful for raw CSV-backed runs.

The flow is:

1. `inmemory`: validate the raw CSV dataset using `basic`, `full`, or `none`, then build the provider.
2. `grain`: skip raw CSV validation, build the Grain provider, and validate the artifact manifest during provider construction.

If you choose `--episode-provider grain`, the runner still needs a built training-store artifact directory. If those artifacts are missing or stale, the run fails when `GrainEpisodeProvider` is constructed.
In Grain mode, the raw CSV files are not consulted by the runner; only the artifact directory needs to be valid.

So:

- use `basic` for normal CSV-backed runs
- use `full` when you want strict row-level schema QA
- build Grain artifacts separately before using `--episode-provider grain`
- use `--artifacts-dir` when the training-store output lives outside `<data-path>/artifacts`

## Related Pages

- [Validation workflow](validation/workflow.md)
- [Validation quickstart](validation/quickstart.md)
- [Schema reference](validation/schema-reference.md)
- [Training docs](training.md)
