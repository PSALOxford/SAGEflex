# Device-data validation

SAGEflex validates the configured device-type CSV files when it constructs the
episode provider. This is the only validation path used by `src/train.py` and
`src/test.py`.

There are no `none`, `basic`, or `full` runtime modes. Invalid data cannot be
skipped, and a manifest is neither read nor used as a fallback.

The same strict validation runs for `data_storage="auto"`, `"memory"`, and
`"disk"`. Storage selection never suppresses a CSV error.

## Configuration checks

The loader first resolves every concrete device from `agent_configs`.
`device_data` must then:

- be a non-empty dictionary;
- contain exactly the device types used by the concrete devices;
- define exactly `path` and `shared` for each type;
- use a real Boolean for `shared`;
- point to an existing file whose suffix is `.csv`.

Missing types and unused types both fail. This keeps one unambiguous data
configuration for each experiment.

## CSV checks

Every CSV must contain:

- `time_idx`
- `device_id`
- every exact unit-bearing column required by its device type

The accepted columns are listed in the
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md). Names are
case-sensitive. For example, `demand__MW`, `demand`, and `Demand__kW` do not
match `demand__kW`.

For every selected source ID, the loader requires:

- a non-empty string `device_id`;
- integer `time_idx`;
- one row per `(device_id, time_idx)`;
- a contiguous `time_idx` sequence with step 1;
- the same complete timeline as the other selected IDs and type CSVs;
- numeric, finite signal values.

With `shared=False`, the number of unique CSV IDs must be at least the number
of configured devices of that type. With `shared=True`, the first
lexicographically sorted ID is used for all devices of that type.

The common timestep count must be at least one full episode and must be exactly
divisible by `config.episode_length`. `config.episode_length` must also equal
the environment horizon.

## Deliberately unsupported behavior

The runtime does not:

- rename columns;
- parse units from arbitrary text or convert units;
- fill missing signal columns;
- intersect different timelines;
- interpolate or resample data;
- synthesize demand, solar, prices, or temperature;
- read static device parameters from CSV;
- search for another path when a configured path fails;
- convert a legacy manifest dataset.

Prepare training-ready CSVs before starting an experiment. Failures include the
device type and path so the source file can be corrected directly.

## Compact validated representation

After validation, the provider retains selected profiles by device type.
Grain batch leaves have shape `(B, P_type, T)` and dtype `float32`.
`shared=True` retains one profile for that type and keeps the device mapping as
metadata outside the batch.

Only the heat-pump branch contains `outdoor_temp`. Battery and generator
branches do not contain a temperature leaf, and the runtime does not create
padded temperature histories. The environment scatters only the current
timestep into transient concrete-device vectors; its state does not retain
full episode histories.

`data_storage="auto"` uses the compact signal byte count when comparing with
the 512 MiB threshold. Disk mode uses provider-owned temporary memory-mapped
files. Those files are derived runtime storage, not a dataset format or a
validation fallback. CSV parsing and validation occur before memory-map
creation, so disk mode reduces steady-state host memory only. It neither caps
startup host-memory peak nor changes the full compact batch transferred to the
accelerator.

## Quick validation

The normal runner validates all files before it creates the trainer:

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

For a short repository example, use the smoke config above. Its input files are
documented in
`src/sageflex/data/envs/example_device_data/README.md`.

## Legacy tooling

The code under `src/sageflex/data/validation/`, the manifest schemas, and the
old manifest-based training-store pipeline are retained for standalone legacy
artifact work. They describe a different dataset format. The normal
Grain-backed train/test entrypoints neither invoke them nor fall back to them.
