# Runtime data validation

SAGEflex validates agent and device profile CSVs while constructing the Grain
episode provider. The same strict path is used by `sageflex train` and
`sageflex evaluate` for `data_storage="auto"`, `"memory"`, and `"disk"`.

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

The built-in data-backed device types are `demand`, `solar`, and `heat_pump`.
Their immutable `ProfileSchema` values live on their `DeviceSpec` entries;
the agent-meter tariff schema lives on `AgentSpec`. Battery and generator specs
have no profile schema, so their sharing entries are rejected. A custom
data-backed spec adds its own exact group, signals, units, and optional scale
parameter in that same authoritative place.

This signature check includes agent name and order plus every device's owner,
name, type, order, selected profile schemas, and canonical float32 profile
scale. The built-in demand and solar schemas name `peak_power_kW` as their
scale parameter; targets of an unscaled schema use the identity scale `1.0`.
Profile-free devices are not profile targets. This prevents a provider
built from one same-sized config or catalog from being silently reused with
another.

## CSV checks

The built-in specs require these canonical signals:

| profile group | canonical signal | required CSV/source unit |
|---|---|---|
| `agent` | `import_price`, `export_price` | `GBP_per_kWh` |
| `demand` | `demand` | `unitless` |
| `solar` | `solar` | `unitless` |
| `heat_pump` | `outdoor_temp` | `degC` |

`manifest.json` maps each canonical signal to one exact CSV column, so datasets
may choose different unit-bearing column names without changing Python code.
Every signal column must use `<feature>__<unit>`, and the unit suffix must
equal the source unit above. Feature names may vary by dataset. The declared
columns are case-sensitive. Extra CSV columns are ignored.

For every CSV row, the loader requires a non-empty ID, integer time, numeric
finite signals, and every declared signal bound. An unused malformed row still
fails validation; the loader does not silently filter bad data.

For every selected source ID, it additionally requires:

- contiguous time values using the manifest's positive integer step;
- exactly one row per `(ID, time)`;
- the same complete timeline as every other selected source and CSV;

With `shared=False`, a CSV must have at least as many unique source IDs as
configured targets. With `shared=True`, all targets use the first
lexicographically sorted source ID.

The common timeline length must be positive and exactly divisible by
`config.episode_length`; that episode length must match the environment horizon.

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

At environment step time, every compact source row is gathered and scaled once
into an immutable, schema-named `profile_values[group][signal]` leaf. Each leaf
is `float32 (N_target,)`, where `N_target` is the exact number of configured
consumers for that profile group. Agent tariffs therefore have shape `(A,)`,
while demand, solar, heat-pump, and custom device signals each keep their own
exact target count. No profile is padded to the global physical-device count
`D`, and full episode histories are not stored in environment state.

`ProfileSignal.unit` describes the CSV and compact source value before static
scaling. A schema may name one `scale_parameter` only when it has one signal;
the owning block contract documents the post-scale device-input unit. Built-in
`demand__unitless * peak_power_kW` and `solar__unitless * peak_power_kW`
therefore reach their blocks as kW. Multi-signal schemas remain unscaled so a
temperature cannot accidentally inherit a power scale.

Bounds belong to signal semantics rather than units. The built-in normalized
demand and solar signals explicitly declare `[0, 1]`; an arbitrary custom
`unitless` signal is finite but otherwise unbounded unless its schema declares
`minimum`, `maximum`, or both. Bounds are canonical stored-data bounds:
`ProfileSignal` rounds each endpoint outward once to finite `float32`, and
loading checks both the parsed CSV value and the stored `float32` value against
that endpoint. Thus an exact decimal endpoint such as `0.1` remains valid after
storage instead of becoming an unattainable Python-float boundary one ULP away.

The first load validates the source CSVs and writes immutable compact `.npy`
arrays under `<dataset>/.sageflex-cache`. The cache fingerprint covers the
manifest content, required CSV resolved paths and filesystem identity metadata,
ordered profile schemas (including optional bounds), target counts, `shared`
settings, and source units. An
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

The normal runner validates its inputs before constructing the selected learner:

```bash
sageflex train conf/ippo_hems_smoke_2node.py
```

The exact authoring contract is in the
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md).

## Legacy tooling

`src/sageflex/data/validation/` and the old training-store pipeline describe a
separate v0.1 artifact format. The public train/evaluate entrypoints do not
invoke or fall back to that machinery.
