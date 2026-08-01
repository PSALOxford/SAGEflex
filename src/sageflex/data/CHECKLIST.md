# Runtime profile-data checklist

Use this checklist for the CSV workflow consumed by `sageflex train` and
`sageflex evaluate`.

## Config

- [ ] `agent_configs` lists every logical agent and ordered physical device.
- [ ] Every device has a non-empty selected `DeviceSpec.type_name` and
  `device_name`.
- [ ] Each agent owns at least one selected device whose `DeviceSpec` declares
  `controllable=True`; built-in examples are battery, heat pump, and generator.
- [ ] Passive devices define no action, state, or constraint fields.
- [ ] Static physical parameters remain in device config.
- [ ] Every scaled schema target defines its finite positive
  `ProfileSchema.scale_parameter` value; built-in demand/solar use
  `peak_power_kW`.
- [ ] `profile_data` contains exactly dataset-directory `path` and `shared`.
- [ ] `shared` contains exactly the selected agent/device profile groups.
- [ ] A profile-free device has no `shared` entry.
- [ ] The dataset contains one strict v0.2 `manifest.json`.
- [ ] Every manifest file path is relative and names an existing `.csv`.
- [ ] `episode_length` matches `round(hours / dt)`.
- [ ] `data_storage` is `auto`, `memory`, or `disk`.
- [ ] The provider is rebuilt after changing agent/device names, types,
  ownership, or order.

## Manifest and columns

- [ ] The manifest declares one common integer time column and positive step.
- [ ] Every group declares one CSV, ID column, and canonical signal mapping.
- [ ] Every selected `DeviceSpec.profile_schema.group` equals its
  `DeviceSpec.type_name`.
- [ ] Every group contains exactly the canonical signals declared by its
  selected `ProfileSchema`.
- [ ] Each mapped signal column uses `<feature>__<unit>` with the exact source
  unit declared by its `ProfileSignal`.
- [ ] Spelling and case match the manifest; values already use the stated units.

## IDs and timeline

- [ ] Every selected ID is non-empty.
- [ ] `(ID, time_idx)` pairs are unique.
- [ ] Time values are integer and contiguous with the manifest-declared step.
- [ ] All selected IDs and configured CSVs have the same timeline.
- [ ] Required values are numeric and finite.
- [ ] Every value satisfies only the optional bounds declared by its selected
  `ProfileSignal`; built-in demand/solar declare `[0, 1]`.
- [ ] With `shared=False`, each file has enough unique IDs for its targets.
- [ ] Timeline length is divisible by `episode_length`.

## Physical meaning

- [ ] Built-in demand is positive load and built-in solar is negative load.
- [ ] A single-signal scaled schema has a documented block-input unit;
  built-in demand/solar multiply their unitless source by `peak_power_kW` and
  receive kW.
- [ ] Multiple passive devices are intentional because their power adds.
- [ ] Agent tariffs are applied once after all owned-device power is summed.
- [ ] `shared=True` intentionally maps one source trajectory to all targets in
  that group.

## Compact runtime

- [ ] Grain is the episode loader in every storage mode.
- [ ] Every batch leaf is `float32 (B, P_group, T)`.
- [ ] `shared=True` stores one source profile rather than one copy per target.
- [ ] Static target/source mappings remain outside the Grain batch.
- [ ] Every state profile leaf is current `float32 (N_target,)`, where
  `N_target` is the exact number of consumers in that selected group.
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
