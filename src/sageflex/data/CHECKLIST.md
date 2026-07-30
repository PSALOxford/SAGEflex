# Device-data checklist

Use this checklist for the CSV workflow consumed by `src/train.py` and
`src/test.py`.

## Config

- [ ] `agent_configs` lists every logical agent and ordered concrete device.
- [ ] Every device has a non-empty `type` and `device_name`.
- [ ] Static physical parameters remain in the device config.
- [ ] `device_data` contains exactly the used device types.
- [ ] Each type entry contains exactly `path` and Boolean `shared`.
- [ ] Every path points to an existing `.csv` file.
- [ ] `episode_length` is positive and matches `round(hours / dt)`.
- [ ] `data_storage` is exactly `auto`, `memory`, or `disk`.

## Exact CSV columns

- [ ] Every file has `time_idx` and `device_id`.
- [ ] Battery has:
  - [ ] `import_price__GBP_per_kWh`
  - [ ] `export_price__GBP_per_kWh`
  - [ ] `demand__kW`
  - [ ] `solar__kW`
- [ ] Heat pump has all battery columns plus:
  - [ ] `outdoor_temp__degC`
- [ ] Generator has the same time-varying columns as battery.
- [ ] Column spelling and case are exact; values are already in the stated
  units.

## IDs and timelines

- [ ] Every selected `device_id` is non-empty.
- [ ] `(device_id, time_idx)` pairs are unique.
- [ ] `time_idx` is integer and contiguous with step 1.
- [ ] Selected IDs and all configured type files have the same timeline.
- [ ] Required signal values are numeric and finite.
- [ ] With `shared=False`, the file has at least as many unique IDs as config
  devices of that type.
- [ ] The total timestep count is divisible by `episode_length`.

## Physical meaning

- [ ] Demand and solar are assigned per concrete device.
- [ ] A whole-home demand/solar profile is not accidentally repeated on
  several owned devices.
- [ ] Each device profile has the intended import/export tariff; use identical
  series across an agent's devices when they share one retail tariff.
- [ ] `shared=True` intentionally repeats demand, solar, prices, and any other
  schema fields for that type at each mapped concrete device.

## Compact runtime

- [ ] Grain is the single episode iterator; storage mode does not select a
  different loader.
- [ ] Every batch signal is `float32` with shape `(B, P_type, T)`.
- [ ] `shared=True` stores one source profile (`P_type=1`) rather than one copy
  per configured device.
- [ ] Profile/device mapping metadata remains outside the Grain batch.
- [ ] Only the heat-pump branch contains `outdoor_temp`.
- [ ] Battery and generator branches have no padded temperature history.
- [ ] Environment state contains current `(D,)` signal values, not full
  `(D, T)` or `(P_type, T)` histories.
- [ ] Per-step gather/scatter workspaces are transient.
- [ ] In `auto`, compact signal bytes at or below 512 MiB resolve to memory and
  larger data resolves to disk.
- [ ] Disk mode uses provider-owned temporary mmap storage; no cache path or
  artifact preparation is required.

## Verify

Run from the repository root and inspect the printed source-ID mapping:

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

The provider must fail rather than guess or repair invalid input. It performs
no unit conversion, resampling, interpolation, signal synthesis, path search,
manifest lookup, or legacy-format fallback.

See:

- `docs/tutorials/06_dataset_authoring.md`
- `docs/data-validation.md`
- `src/sageflex/data/envs/example_device_data/README.md`

The older manifest validator and manifest-based training-store modules are
legacy tooling for their previous artifact format, not part of this checklist.
The normal runtime itself uses Grain.
