# Runtime data validation

SAGEflex validates agent and device profile CSVs while constructing the Grain
episode provider. The same strict path is used by `src/train.py` and
`src/test.py` for `data_storage="auto"`, `"memory"`, and `"disk"`.

There is no optional validation mode or legacy fallback.

## Configuration checks

The runtime requires:

- `profile_data` to contain exactly dataset-directory `path` and `shared`;
- `shared` keys to match `agent` and the configured data-backed device types;
- every sharing value to be a real Boolean;
- the directory to contain one strict v0.2 `manifest.json`;
- every manifest group file to name an existing relative `.csv` file;
- the provider's ordered agent/device identity, type, and passive peak signature
  to match the environment config exactly.

Only `demand`, `solar`, and `heat_pump` are data-backed device types. Battery
and generator sharing entries are rejected.

This signature check includes agent name and order plus every device's owner,
name, type, order, and canonical float32 profile scale. The scale is
`peak_power_kW` for demand and solar and `1.0` for other devices. It prevents a
provider built from one same-sized config from being silently reused with
another.

## CSV checks

The runtime requires these canonical signals:

| profile group | canonical signal | required runtime unit |
|---|---|---|
| `agent` | `import_price`, `export_price` | `GBP_per_kWh` |
| `demand` | `demand` | `unitless` |
| `solar` | `solar` | `unitless` |
| `heat_pump` | `outdoor_temp` | `degC` |

`manifest.json` maps each canonical signal to one exact CSV column, so datasets
may choose different unit-bearing column names without changing Python code.
Every signal column must use `<feature>__<unit>`, and the unit suffix must
equal the runtime unit above. Feature names may vary by dataset. The declared
columns are case-sensitive. Extra CSV columns are ignored.

For every selected source ID, the loader requires:

- a non-empty ID;
- integer, contiguous time values using the manifest's positive integer step;
- exactly one row per `(ID, time)`;
- the same complete timeline as every other selected source and CSV;
- numeric, finite signal values.
- unitless demand and solar values in the closed interval `[0, 1]`.

With `shared=False`, a CSV must have at least as many unique source IDs as
configured targets. With `shared=True`, all targets use the first
lexicographically sorted source ID.

The common timeline length must be positive, divide exactly into
`config.episode_length`, and match the environment horizon.

## Deliberately unsupported behavior

The runtime does not infer columns, convert units, fill missing signals,
intersect timelines, interpolate, resample, synthesize profiles, read static
device parameters from CSV, search alternate paths, execute preprocessing
pipelines, or translate legacy manifests.

Failures name the config group and source path so the CSV can be corrected.

Every demand or solar block must define a finite positive `peak_power_kW`.
The environment gathers only the current normalized value and multiplies it
by that device's peak. Full histories remain compact and are never copied per
device.

## Validated representation

Every stored signal is a NumPy or memory-mapped `float32 (P_group, L)` array.
Every Grain leaf is `float32 (B, P_group, T)`. Agent/device-to-source mappings
remain outside the batch, so `shared=True` does not duplicate full histories.

At environment step time, current values are mapped to `float32 (A,)` agent
tariffs and `float32 (D,)` device signals. Full episode histories are not
stored in environment state.

The first load validates the source CSVs and writes immutable compact `.npy`
arrays under `<dataset>/.sageflex-cache`. The cache fingerprint covers the
manifest content, required CSV resolved paths and filesystem identity metadata,
selected groups, target counts, `shared` settings, and runtime units. An
unchanged subsequent load validates the small manifest files and opens the
cache without parsing CSV rows.

`data_storage="auto"` compares the cached compact arrays with a 512 MiB
threshold. Small arrays are copied into host memory; large arrays remain
read-only memory maps. A changed source fingerprint builds a new cache entry.
The CSVs and `manifest.json` remain the source of truth.

Cache hits intentionally do not hash every byte of large CSV and NPY files:
doing so would force full-dataset reads and defeat mmap's on-demand behavior.
The cache therefore assumes its generated directory and source-file metadata
are trustworthy. If files are copied by tools that preserve identity metadata,
or cache corruption is suspected, delete `.sageflex-cache`; the next load
strictly validates the CSV rows and rebuilds it. Invalid cache JSON, missing
arrays, and dtype or shape mismatches fail explicitly rather than falling back.

## Quick validation

The normal runner validates its inputs before constructing the trainer:

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

The exact authoring contract is in the
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md).

## Legacy tooling

`src/sageflex/data/validation/` and the old training-store pipeline describe a
separate v0.1 artifact format. The Grain train/test entrypoints do not invoke
or fall back to that machinery.
