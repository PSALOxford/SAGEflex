# Runtime profile-data checklist

Use this checklist for the CSV workflow consumed by `sageflex train` and
`sageflex evaluate`.

## Config

- [ ] `agent_configs` lists every logical agent and ordered physical device.
- [ ] Every device has a non-empty supported `type` and `device_name`.
- [ ] Each agent owns at least one controllable battery, heat pump, or generator.
- [ ] Passive demand and solar devices define no action fields.
- [ ] Static physical parameters remain in device config.
- [ ] Every demand and solar block defines a finite positive `peak_power_kW`.
- [ ] `profile_data` contains exactly dataset-directory `path` and `shared`.
- [ ] `shared` contains `agent` plus exactly the configured `demand`, `solar`,
  and `heat_pump` groups.
- [ ] Battery and generator have no `shared` entry.
- [ ] The dataset contains one strict v0.2 `manifest.json`.
- [ ] Every manifest file path is relative and names an existing `.csv`.
- [ ] `episode_length` matches `round(hours / dt)`.
- [ ] `data_storage` is `auto`, `memory`, or `disk`.
- [ ] The provider is rebuilt after changing agent/device names, types,
  ownership, or order.

## Manifest and columns

- [ ] The manifest declares one common integer time column and positive step.
- [ ] Every group declares one CSV, ID column, and canonical signal mapping.
- [ ] Agent signals are exactly `import_price` and `export_price`.
- [ ] Demand, solar, and heat-pump signals are exactly `demand`, `solar`, and
  `outdoor_temp`, respectively.
- [ ] Each mapped signal column uses `<feature>__<unit>` with runtime unit
  `GBP_per_kWh`, `unitless`, or `degC` as appropriate.
- [ ] Spelling and case match the manifest; values already use the stated units.

## IDs and timeline

- [ ] Every selected ID is non-empty.
- [ ] `(ID, time_idx)` pairs are unique.
- [ ] Time values are integer and contiguous with the manifest-declared step.
- [ ] All selected IDs and configured CSVs have the same timeline.
- [ ] Required values are numeric and finite.
- [ ] Unitless demand and solar values lie in `[0, 1]`.
- [ ] With `shared=False`, each file has enough unique IDs for its targets.
- [ ] Timeline length is divisible by `episode_length`.

## Physical meaning

- [ ] Demand is positive load and solar is negative load.
- [ ] Demand and solar shapes are scaled by their own `peak_power_kW`.
- [ ] Multiple passive devices are intentional because their power adds.
- [ ] Agent tariffs are applied once after all owned-device power is summed.
- [ ] `shared=True` intentionally maps one source trajectory to all targets in
  that group.

## Compact runtime

- [ ] Grain is the episode loader in every storage mode.
- [ ] Every batch leaf is `float32 (B, P_group, T)`.
- [ ] `shared=True` stores one source profile rather than one copy per target.
- [ ] Static target/source mappings remain outside the Grain batch.
- [ ] State tariffs are current `float32 (A,)` values.
- [ ] State device signals are current `float32 (D,)` values.
- [ ] Actions and policy-observation rows are sized by controllable devices
  `C`, not all devices `D`.
- [ ] Environment state contains no full episode histories.
- [ ] `auto` selects memory at or below 512 MiB and disk above it.

## Verify

Run from the repository root and inspect the printed mappings:

```bash
uv run sageflex train conf/ippo_hems_smoke_2node.py
```

The provider fails instead of guessing or repairing invalid input. It performs
no unit conversion, resampling, interpolation, synthesis, path search,
preprocessing pipeline, or legacy fallback.

See:

- `docs/tutorials/06_dataset_authoring.md`
- `docs/data-validation.md`
- `src/sageflex/data/envs/example_device_data/README.md`
