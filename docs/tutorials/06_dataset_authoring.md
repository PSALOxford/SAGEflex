# Dataset Authoring Guide

This guide explains how to create a dataset that works with `src/train.py` and the `BaseEpisodeProvider` loading path.

Use this when you want to:

- build your own CSV dataset
- validate it against the current schema and contract system
- train with `--episode-provider inmemory` or `--episode-provider grain`

For low-level schema details, see [Data Validation](../data-validation.md) and the validator reference under `src/sageflex/data/validation/docs/`.

## 1. What `src/train.py` expects

The training runner does three things with your dataset:

1. loads a Python config file
2. reads `config.agent_configs` to determine how many devices the run expects
3. loads the dataset through an episode provider

The important command-line arguments are:

```bash
uv run src/train.py \
  --config conf/ippo_hems_smoke_2node.py \
  --data-path /path/to/dataset \
  --validation basic \
  --episode-provider inmemory
```

Key behavior:

- `--data-path` points at the dataset folder containing `manifest.json` and the CSV files.
- `--validation basic` runs the fast raw-CSV checks before training.
- `--validation full` adds the slower row-by-row schema scan.
- `--episode-provider inmemory` validates and loads the raw CSV data directly.
- `--episode-provider grain` skips raw CSV validation and reads the training-store artifacts instead.

The runner uses `manifest.json` to discover:

- `episode_length`
- file names
- signal column mappings
- preprocessing settings
- the block contract variant

It also checks that the dataset device count matches the configured `agent_configs`.

## 2. Recommended dataset layout

Keep one folder per dataset:

```text
my_dataset/
  manifest.json
  import_price.csv
  export_price.csv
  demand.csv
  solar.csv
  temperature.csv
  agent_config.py
```

If you use the Grain provider, the folder also needs a built training-store artifact directory, usually:

```text
my_dataset/
  artifacts/
    artifacts.manifest.json
    ...
```

The exact artifact contents are produced by `src/sageflex/data/build_training_store.py`.

## 3. Write the manifest first

`manifest.json` is the control plane for the dataset. It tells the validator how to interpret the CSV files and how to align them with the contract system.

Minimum fields to define:

- `schema_version`
- `dataset_id`
- `episode_length`
- `time_axis`
- `block_contract_variant`
- `signal_units`
- `files`
- `signal_mappings`

Use this page as the authoring checklist, and keep the exact field meanings in sync with the schema reference.

### Time axis

Choose one of the two supported modes:

- `datetime`
  - set `timezone`
  - set `time_axis.frequency_minutes`
- `index`
  - set `time_axis.step`

Use `datetime` when your source data has real timestamps.
Use `index` when the data is already an ordered step index.

### Files and mappings

The file section binds signal names to filenames. The mappings section tells the validator which source CSV columns should be treated as canonical fields.

The dataset validator expects mappings for the active signals resolved from the contract and `agent_configs`.

Example shape:

```json
{
  "files": {
    "import_price": "import_price.csv",
    "export_price": "export_price.csv",
    "demand": "demand.csv",
    "solar": "solar.csv",
    "temperature": "temperature.csv"
  },
  "signal_mappings": {
    "import_price": {
      "time_col": "time_idx",
      "device_id_col": "device_id",
      "import_price_col": "import_price"
    }
  }
}
```

## 4. Define `agent_configs` separately

`agent_configs` does not live in the manifest. It belongs in the external Python config file passed to training and validation.

That config is what `src/train.py` reads before it constructs the provider.

Use `agent_configs` to describe:

- how many grouped agents exist
- which devices each agent owns
- what device types the contract resolver should expect

For example, a simple HEMS-style dataset might look like:

```python
config = {
    "agent_configs": [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
                {"type": "heat_pump", "device_name": "heat_pump_main"},
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
                {"type": "heat_pump", "device_name": "heat_pump_main"},
            ],
        },
    ]
}
```

The total number of concrete devices must match the dataset columns that are supposed to vary by device.

## 5. Pick the contract variant

The dataset manifest declares `block_contract_variant`, and the validation path uses that variant together with `agent_configs` to decide which `(signal, device)` pairs are required.

Practical rule:

- keep the dataset manifest and the external config aligned
- if the contract changes, update both the dataset expectations and the validation config

This is the main place where a dataset can be structurally valid but still fail validation: the files exist, but the active contract requires different signals than the dataset supplies.

## 6. Decide whether you need preprocessing

If your raw CSV cadence already matches the target `episode_length`, keep preprocessing minimal.

If your source cadence is different, declare it in `manifest.preprocessing.pipeline` and let validation perform the transformation before loading.

The current built-in examples use this pattern:

- resample raw cadence to `episode_length`
- synthesize demand from price + solar where needed
- clip generated demand to stay non-negative

That is the right shape when you want to store raw source cadence but still train on a fixed episode length.

## 7. Validate before training

Use the standalone validator first when you are iterating on a new dataset:

```bash
uv run python src/sageflex/data/validation/validator.py \
  /path/to/dataset \
  --config /path/to/agent_config.py
```

Then run training with the in-memory provider:

```bash
uv run src/train.py \
  --config conf/ippo_hems_smoke_2node.py \
  --data-path /path/to/dataset \
  --episode-provider inmemory
```

If you want artifact-backed loading:

```bash
uv run python src/sageflex/data/build_training_store.py /path/to/dataset
uv run src/train.py \
  --config conf/ippo_hems_smoke_2node.py \
  --data-path /path/to/dataset \
  --episode-provider grain
```

When `grain` is selected, the runner validates the artifact manifest instead of the raw CSV files.

## 8. Common failure modes

Most dataset issues fall into one of these buckets:

- `num_devices mismatch`
  - the config expects a different number of concrete devices than the dataset supplies
- missing `manifest.json`
  - the runner cannot determine `episode_length` or file mappings
- missing signal mapping
  - the manifest file exists, but one of the required canonical columns is not mapped
- stale or missing training-store artifacts
  - the `grain` provider needs an artifact directory built from the same source dataset
- contract mismatch
  - the chosen contract variant requires signals that the dataset does not provide

## 9. Where to look next

- [Data Validation](../data-validation.md)
- `src/sageflex/data/CHECKLIST.md`
- `src/sageflex/data/validation/docs/schema-reference.md`
- `src/sageflex/data/validation/docs/workflow.md`
- `src/train.py`
