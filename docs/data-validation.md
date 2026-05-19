# Data Validation

This page defines the required inputs, execution flow, and validation semantics for SAGEflex time-series datasets.

## Process Overview

The numbered steps in the flowchart map to concrete implementation points below.

```{mermaid}
flowchart TB
    classDef user fill:#eaf7ff,stroke:#2a6f97,stroke-width:2px
    classDef internal fill:#fff8dc,stroke:#c28f00,stroke-width:2px
    classDef preprocess fill:#eef9f1,stroke:#2f7d4a,stroke-width:2px
    classDef val fill:#fff1f0,stroke:#b23a48,stroke-width:2px
    classDef output fill:#f6efff,stroke:#7a4bb7,stroke-width:2px

    Manifest["[1] **manifest.json**"]:::user
    CSV["[2] **Data signal files**<br/>price/demand/solar/temperature.csv"]:::user
    Cfg["[3] **Agent config**<br/><code>config['agent_configs']</code>"]:::user
    ContractProvider["[4] **Contract Provider**"]:::internal
    Resolver["[5] **Requirement Resolver**<br/>resolve required (signal,device)"]:::internal
    Canonical["[6] **CSV loader**<br/>required dataset signals only"]:::internal
    Preprocess["[7] **Preprocessing pipeline**<br/>ordered manifest steps"]:::preprocess
    SchemaChecks["[8] **Per-signal schema checks**<br/>data type and numeric domain checks"]:::val
    InterFileChecks["[9] **Inter-file checks**<br/>device consistency, overlap, episode feasibility"]:::val
    Report["[10] **Validation report**"]:::output

    Cfg --> Resolver
    Manifest --> ContractProvider
    ContractProvider --> Resolver
    Manifest --> Canonical
    CSV --> Canonical
    Resolver --> Canonical
    Canonical --> Preprocess
    Preprocess --> SchemaChecks
    SchemaChecks --> InterFileChecks
    InterFileChecks --> Report
```

### User inputs (blue):

1. **manifest.json**: dataset metadata (`time_axis`, `files`, `signal_mappings`, `block_contract_variant`).
2. **Data signal files**: CSV inputs referenced by `manifest["files"]`.
3. **Agent config**: external Python config exposing `config["agent_configs"]`.

### Internal components (yellow):

4. **Contract Provider**: selected through `get_contract_set(...)`. Implementations:
   - `RegistryBlockSignalContractProvider`
   - `JsonBlockSignalContractProvider`
   - `EnvClassBlockSignalContractProvider`
5. **Requirement Resolver**: `resolve_block_signal_requirements(...)` determines which `(signal, device)` pairs are required.
6. **CSV loader**: `_canonicalize_signal_df(...)` reads required CSVs and applies mappings into canonical columns.

Block Signal Contracts define the input signal for each device block type (e.g. `battery`, `heat_pump`, `gen`). A contract set (e.g. `hems-block-signals`) is a collection of contracts, one for each block type, and is selected via `manifest["block_contract_variant"]` (with optional overrides in `config["block_contract_variants"]`). This framework streamlines the data loading and validation process ensuring that all required signal are declared in the manifest, present in the CSV data files and are correctly mapped to the expected column names.

### Preprocessing (green):

7. **Preprocessing pipeline**: `apply_preprocessing_pipeline(...)` runs ordered steps from `manifest["preprocessing"]["pipeline"]`.

### Validation (red):

8. **Per-signal schema checks**: row schema, numeric, time parsing, monotonicity.
9. **Inter-file checks**: device consistency and contiguous overlap checks across required signals.

### Output (purple):

10. **Validation report**: `ValidationReport` output from `validate_dataset(...)`.

## Required Inputs

Validation requires:

1. A dataset directory containing `manifest.json` and CSV files.
2. A Python config file exposing `config["agent_configs"]`.

### Dataset directory layout

```text
my_dataset/
  manifest.json
  price.csv
  demand.csv
  solar.csv
  temperature.csv      # optional unless required by resolved block requirements
```

### Config file shape

```python
config = {
    "agent_configs": [
        {
            "agent_name": "agent_home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_0"},
                {"type": "heat_pump", "device_name": "hp_0"},
            ],
        }
    ],
    "block_contract_variant": "hems-block-signals",
    "block_contract_variants": {
        "battery": "hems-block-signals",
        "heat_pump": "hems-block-signals",
    },
}
```

## Manifest Structure

Minimal manifest skeleton:

```json
{
  "schema_version": "0.1.0",
  "dataset_id": "my_dataset_v1",
  "episode_length": 96,
  "block_contract_variant": "hems-block-signals",
  "signal_units": {
    "import_price": "gbp_per_kwh",
    "export_price": "gbp_per_kwh",
    "demand": "kw",
    "solar": "kw",
    "outdoor_temp": "celsius"
  },
  "time_axis": {
    "type": "index",
    "step": 1
  },
  "files": {
    "price": "price.csv",
    "demand": "demand.csv",
    "solar": "solar.csv",
    "temperature": "temperature.csv"
  },
  "signal_mappings": {
    "price": {
      "time_col": "time_idx",
      "device_id_col": "device_id",
      "import_price_col": "import_price",
      "export_price_col": "export_price"
    },
    "demand": {
      "time_col": "time_idx",
      "device_id_col": "device_id",
      "demand_col": "demand"
    },
    "solar": {
      "time_col": "time_idx",
      "device_id_col": "device_id",
      "solar_col": "solar"
    },
    "temperature": {
      "time_col": "time_idx",
      "temperature_col": "outdoor_temp"
    }
  }
}
```

Field roles:

- `block_contract_variant`: default contract set used during requirement resolution.
- `files`: logical signal name to CSV filename mapping.
- `signal_mappings`: source column names to canonical validator names.
- `time_axis`: selects `datetime` or `index` mode and cadence semantics.

### Time-axis options

| Mode | Manifest example | Signal example | Meaning |
|---|---|---|---|
| `datetime` | `"time_axis": {"type": "datetime", "frequency_minutes": 30}, "timezone": "Europe/London"` | `2026-01-01T00:30:00+00:00` or `2026-01-01T00:30:00` | Parse ISO timestamps and require contiguous windows at fixed minute cadence. |
| `index` | `"time_axis": {"type": "index", "step": 1}` | `1` | Parse integer time keys and require contiguous windows with fixed index step. |

Each CSV timestamp can be:

- timezone-aware (e.g. `2026-01-01T00:00:00+00:00`), or
- naive - no offset (e.g. `2026-01-01T00:00:00`).

`manifest.timezone` is used by `_parse_datetime(...)` to:

- localize naive timestamps, or
- convert aware timestamps into one canonical timezone.

For `time_axis.type="datetime"`, timezone is still useful even if rows include `+00:00`.

## Preprocessing Pipeline

Preprocessing is optional and runs before schema/inter-file validation.
The pipeline is explicitly ordered.

```json
{
  "preprocessing": {
    "pipeline": [
      {
        "name": "resample_to_episode_length",
        "target_steps_per_day": 96,
        "source_steps_per_day": {
          "price": 48,
          "demand": 24,
          "solar": 24,
          "temperature": 24
        }
      },
      {
        "name": "synthesize_demand_from_price_solar",
        "seed": 42,
        "randomize": true,
        "min_factor": 0.7,
        "max_factor": 1.3,
        "clip_nonnegative": true
      }
    ]
  }
}
```

Semantics:

- Step order is strict: output of step `i` is input of step `i+1`.
- Unknown step names and malformed pipeline items raise validation errors.

### Valid Preprocessing Steps

The {data}`~src.sageflex.data.validation.preprocessing.StepRegistry` in {mod}`src.sageflex.data.validation.preprocessing` contains the valid preprocessing step names and their implementations. Current steps include:

- `resample_to_episode_length`: resamples all signals to a common episode-aligned cadence.
- `synthesize_demand_from_price_solar`: creates synthetic demand signal based on price and solar with optional randomization.

## Execution

SAGEflex supports two input styles for `agent_configs`:

1. **CLI config file**: pass `--config /path/to/file.py`.
   The file must define `config["agent_configs"]`.
2. **Programmatic API**: call `validate_dataset(...)` and pass `agent_configs` directly.

### Method 1: CLI config file

```bash
uv run python src/sageflex/data/validation/validator.py \
  /path/to/dataset \
  --config /path/to/agent_config.py
```

An example dataset is available at `src/sageflex/data/validation/toy_data/`. Try it out with:

```bash
uv run python src/sageflex/data/validation/validator.py \
  src/sageflex/data/validation/toy_data/ \
  --config src/sageflex/data/validation/toy_data/agent_config.py
```

Optional override:

```bash
uv run python src/sageflex/data/validation/validator.py \
  /path/to/dataset \
  --config /path/to/agent_config.py \
  --contract-variant hems-block-signals
```

The config file can live anywhere (`conf/`, dataset folder, tests, etc.) as long
as it defines:

```python
config = {
    "agent_configs": [
        {"agent_name": "agent_0", "devices": [{"type": "battery", "device_name": "bat_0"}]}
    ]
}
```

### Method 2: Programmatic API

```python
from pathlib import Path
from sageflex.data.validation.validator import validate_dataset

agent_configs = [
    {"agent_name": "agent_0", "devices": [{"type": "battery", "device_name": "bat_0"}]}
]

report = validate_dataset(Path("/path/to/dataset"), agent_configs=agent_configs)
print(report.ok, report.errors)
```

## Acceptance Criteria

| Area | Required behavior |
|---|---|
| Agent config | `config["agent_configs"]` is present and non-empty |
| Required signals | All contract-required signals have `files` + `signal_mappings` entries |
| Numeric validity | no `NaN`, no `inf`; `demand >= 0`, `solar >= 0`; negative prices allowed |
| Time validity | valid time parsing and strictly increasing per device |
| Episode feasibility | at least one contiguous overlap window of length `episode_length` |
| Preprocessing config | valid ordered `preprocessing.pipeline` with known step names |

## Reference Datasets

The following fixtures are maintained under `src/sageflex/data/validation/`:

- `toy_data`
- `toy_data_index`
- `toy_data_invalid_missing_column`
- `toy_data_invalid_non_monotonic`
- `toy_data_invalid_negative_solar`
- `toy_data_invalid_device_mismatch`
