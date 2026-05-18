# SAGEflex Data Validation Checklist

Use this checklist to prepare data so it passes validation and is ready for SAGEflex runs.

> Note: the docs-site canonical version of this setup now lives at [`/docs/data-validation.md`](/docs/data-validation.md).

## 1) Provide Dataset Files

- [ ] Create a dataset folder (example: `/src/sageflex/data/envs/my_dataset/`)
- [ ] Add `manifest.json`
- [ ] Add CSV files referenced by `manifest.files`:
  - [ ] `price` CSV
  - [ ] `demand` CSV
  - [ ] `solar` CSV
  - [ ] `temperature` CSV (required if your resolved block requirements include `outdoor_temp`)

## 2) Fill Manifest Correctly

- [ ] `schema_version` set (current family: `0.1.x`)
- [ ] `dataset_id` set
- [ ] `episode_length` set
- [ ] `block_contract_variant` set
- [ ] `time_axis` configured:
  - [ ] `type = "datetime"` with `timezone` + `frequency_minutes`, or
  - [ ] `type = "index"` with `step`
- [ ] `signal_units` provided for:
  - [ ] `import_price`
  - [ ] `export_price`
  - [ ] `demand`
  - [ ] `solar`
  - [ ] `outdoor_temp`
- [ ] `files` entries match real filenames in dataset directory
- [ ] `signal_mappings` entries match real CSV column names

## 3) Provide External Agent Config

- [ ] Create a Python config file with:
  - [ ] `config["agent_configs"]` (non-empty list)
- [ ] Ensure device `type` values match supported block types used by contract resolution (e.g. `battery`, `heat_pump`, `gen`)
- [ ] (Optional) Add:
  - [ ] `config["block_contract_variant"]`
  - [ ] `config["block_contract_variants"]` for per-block overrides

Example A: override the default contract variant globally

```python
config = {
    "agent_configs": [...],
    # Replaces the default for all block types (unless per-block overrides are also set)
    "block_contract_variant": "hems-block-signals",
}
```

Example B: override only part of the default variant (per-block)

```python
config = {
    "agent_configs": [...],
    # Base/default for all blocks
    "block_contract_variant": "hems-block-signals",
    # Override specific block types only; others keep v1
    "block_contract_variants": {
        "battery": "custom-battery-contract",
        "heat_pump": "custom-heatpump-contract",
    },
}
```

## 4) (Optional) Configure Preprocessing Pipeline

If raw CSV cadence differs from target runtime cadence, configure in `manifest.json`:

- [ ] `preprocessing.pipeline` list in desired order
- [ ] Add step `resample_to_episode_length` with `source_steps_per_day` and `target_steps_per_day`
- [ ] Add step `synthesize_demand_from_price_solar` if desired

Example location: `src/sageflex/data/envs/csv_converted/manifest.json`

## 5) Run Validation

```bash
uv run python src/sageflex/data/validation/validator.py \
  /path/to/dataset \
  --config /path/to/agent_config.py
```

- [ ] Validation reports `Validation Successful`
- [ ] No schema/inter-file/preprocessing errors

## 6) Run SAGEflex

After validation passes:

- [ ] Use your training config (for example: `conf/ippo_hems_smoke.py`)
- [ ] Ensure config `agent_configs` is the same structure you validated
- [ ] Run training/evaluation command, e.g.:

```bash
uv run src/train.py --config conf/ippo_hems_smoke.py
```

## Helpful References

- Validation entrypoint: `src/sageflex/data/validation/validator.py`
- Preprocessing pipeline: `src/sageflex/data/validation/preprocessing.py`
- Workflow diagram: [`src/sageflex/data/validation/docs/workflow.md`](/src/sageflex/data/validation/docs/workflow.md)
- Example contracts: `src/sageflex/data/contracts/`
- Example validated dataset: `src/sageflex/data/envs/csv_converted/`
