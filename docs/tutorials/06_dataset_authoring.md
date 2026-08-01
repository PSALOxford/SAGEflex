# Dataset authoring guide

SAGEflex keeps experiment structure in Python and data format in the dataset:

```text
agent_configs + profile_data + episode_length
                    |
                    v
       manifest.json + strict CSV validation
                    |
                    v
          compact profile-group arrays
                    |
                    v
           Grain episode batches
```

The v0.2 manifest is declarative. It contains no preprocessing steps, Python
entry points, variants, defaults, or fallback paths.

## 1. Create the required files

A typical directory is:

```text
my_profiles/
  manifest.json
  agent.csv
  demand.csv
  solar.csv
  heat_pump.csv
```

`manifest.json` is always required. It declares the common time axis and every
available profile group. Battery and generator devices use static config and
do not have profile groups.

The table below documents the built-in `AgentSpec`/`DeviceSpec` schemas. A
custom data-backed device owns its own immutable `ProfileSchema`; the data
loader receives the selected schema tuple and has no built-in device whitelist.
Its schema `group` must exactly equal `DeviceSpec.type_name`.

### Manifest contract

```json
{
  "schema_version": "0.2.0",
  "dataset_id": "my-profiles",
  "time_axis": {
    "column": "time_idx",
    "step": 1
  },
  "groups": {
    "agent": {
      "file": "agent.csv",
      "id_column": "agent_id",
      "signals": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh"
      }
    },
    "demand": {
      "file": "demand.csv",
      "id_column": "device_id",
      "signals": {
        "demand": "demand__unitless"
      }
    },
    "solar": {
      "file": "solar.csv",
      "id_column": "device_id",
      "signals": {
        "solar": "solar__unitless"
      }
    },
    "heat_pump": {
      "file": "heat_pump.csv",
      "id_column": "device_id",
      "signals": {
        "outdoor_temp": "outdoor_temp__degC"
      }
    }
  }
}
```

Group names and signal keys are the runtime semantics. File, ID, time, and
signal-column names describe this particular dataset. They are case-sensitive;
every signal column must use `<feature>__<unit>`. CSV/source units are
`GBP_per_kWh` for prices, `unitless` for normalized demand/solar shapes, and
`degC` for outdoor temperature. The feature portion may vary, but the unit
suffix must match. Extra CSV columns are ignored. The runtime does not infer
aliases or convert units.

`ProfileSignal.unit` applies to this stored value. If a single-signal schema
declares a static scale parameter, its block API and documentation state the
post-scale device-input unit; built-in normalized demand and solar reach their
blocks as kW after multiplication by `peak_power_kW`. Multi-signal schemas
cannot apply one shared scale to signals with different meanings.

A two-agent tariff file begins:

```text
time_idx,agent_id,import_price__GBP_per_kWh,export_price__GBP_per_kWh
0,tariff_0,0.20,0.05
1,tariff_0,0.18,0.05
0,tariff_1,0.22,0.06
1,tariff_1,0.19,0.06
```

A two-device demand file begins:

```text
time_idx,device_id,demand__unitless
0,demand_0,0.70
1,demand_0,0.60
0,demand_1,0.84
1,demand_1,0.76
```

Rows may be interleaved. The loader sorts each selected profile by
`time_idx`.

## 2. Prepare one aligned timeline

Every CSV row must have a non-empty ID, integer time, numeric finite signals,
and satisfy the selected `ProfileSignal` bounds. Unused malformed rows are not
ignored. For every selected source ID, the loader additionally requires:

- there is exactly one row per ID and timestep;
- sorted timesteps are contiguous with the manifest-declared positive step;
- all selected sources share the same complete timeline;

Bounds are attached to signal semantics, not inferred from the unit string.
The built-in demand and solar schemas declare `[0, 1]`. A custom `unitless`
signal may be signed or unbounded; declare `minimum` and/or `maximum` only when
those limits are part of its data contract. Each endpoint is rounded outward to
a finite float32 value, matching the compact arrays used at runtime; source and
stored values are both checked against that canonical endpoint.

All configured CSVs must share that timeline. If its length is `L`:

```text
L >= episode_length
L % episode_length == 0
```

Resample, align, clean, and convert units before writing the files.

## 3. Define physical devices

Model uncontrollable demand and solar as explicit passive devices:

```python
agent_configs = [
    dict(
        agent_name="home_0",
        devices=[
            dict(
                type="battery",
                device_name="battery_main",
                capacity=8.0,
                max_power=3.5,
                end_soc_target=4.0,
            ),
            dict(
                type="heat_pump",
                device_name="heat_pump_main",
                p_rated=3.8,
                p_rated_ref=3.8,
                c_th=2.0,
                r_th=5.0,
                cop=2.25,
                theta_r=20.0,
                end_temp_target=20.0,
                deadband=1.0,
            ),
            dict(
                type="demand",
                device_name="demand_main",
                peak_power_kW=4.0,
            ),
            dict(
                type="solar",
                device_name="solar_main",
                peak_power_kW=3.0,
            ),
        ],
    ),
]
```

`battery`, `heat_pump`, and `gen` are controllable. `demand` and `solar` do
not accept action fields. Every logical agent must own at least one
controllable device.

Static physical parameters remain in `agent_configs`. CSVs contain only the
time-varying signals declared in the manifest. Every demand and solar block
must declare a finite positive `peak_power_kW`.

## 4. Configure the dataset and sharing

```python
config = dict(
    episode_length=96,
    data_storage="auto",
    profile_data={
        # This example config lives in conf/.
        "path": "../data/my_profiles",
        "shared": {
            "agent": False,
            "demand": False,
            "solar": False,
            "heat_pump": True,
        },
    },
    agent_configs=agent_configs,
)
```

`profile_data` contains exactly one dataset-directory `path` and one `shared`
dictionary. Its keys must be `agent` plus the configured data-backed device
types exactly. Every value is a Boolean. Do not add battery or generator keys.
Relative dataset paths are resolved from the Python config file's directory,
not from the process working directory. A programmatically constructed config
therefore needs either an absolute path or a `source_path` identifying its
config file.

The manifest may contain additional valid groups not used by one experiment.
This lets the same dataset bundle support several device configurations.

`data_storage` is `"auto"`, `"memory"`, or `"disk"`. Grain is used in every
mode. The first load builds persistent compact `.npy` files in the operating
system's SAGEflex user cache; later unchanged runs reuse them. Dataset files and
installed package files are never used as cache directories.

## 5. Understand assignment

Targets follow config order; IDs within each CSV are sorted lexicographically.

With `shared=False`, the first `N` source IDs map sequentially to the `N`
targets:

```text
home_0/demand_main -> demand_0
home_1/demand_main -> demand_1
```

Fewer than `N` IDs is an error. Extra IDs are not selected.

With `shared=True`, every target in that group uses the first source:

```text
home_0/heat_pump_main -> hp_0
home_1/heat_pump_main -> hp_0
```

The selected trajectory is stored once. A static mapping outside the Grain
batch points both heat pumps to compact source row zero.

Sharing is independent for agent tariffs, demand, solar, and heat-pump
temperature. It is an experiment choice, so it stays in Python rather than the
dataset manifest. The runner prints every resolved mapping before training.

The provider also stores the exact ordered structure of `agent_configs`:
agent names and each device's owner, name, type, and canonical float32 profile
scale. Each scaled single-signal schema names the target config parameter used
to resolve that value; an unscaled schema target uses `1.0`. The built-in demand
and solar schemas use `peak_power_kW`. The environment rejects a same-sized but
differently ordered config, or one with different resolved scales, instead of
silently remapping or rescaling data. Construct a new provider after changing
that structure.

## 6. Understand the physical model

Each passive device contributes its own power series:

```text
demand device: +(demand__unitless * peak_power_kW)
solar device:  -(solar__unitless * peak_power_kW)
```

Battery, heat-pump, and generator blocks contribute only their controlled
physical power. The environment sums all contributions owned by one logical
agent, then applies that agent's tariff once to the net meter flow.

Scaling happens after the current compact source value is gathered. A shared
profile can therefore drive devices with different peaks without duplicating
its full history.

For a conventional home, use one demand device and one solar device. Multiple
passive devices are valid when the study intentionally models separate loads
or solar installations; their contributions add.

Passive devices do not add policy action dimensions or observation rows.
Their aggregate net demand is included in each controllable device's
observation for the same logical agent.

## 7. Know the compact array contract

Let `L` be total timesteps, `T = episode_length`, `B =
episodes_per_batch`, and `P_group` the number of selected compact profiles in
one group.

| stage | shape | dtype |
|---|---|---|
| common timeline | `(L,)` | NumPy `int64` |
| stored group/signal profiles | `(P_group, L)` | NumPy or memory-mapped `float32` |
| one group/signal episode | `(P_group, T)` | NumPy `float32` |
| one Grain batch leaf | `(B, P_group, T)` | `float32` |

The batch tree contains:

```text
agent/import_price
agent/export_price
demand/demand
solar/solar
heat_pump/outdoor_temp    # only when used
```

There is no rectangular device-by-feature tensor. Agent/device-to-source
mappings are not repeated along `B`, and `shared=True` does not broadcast a
history to every target.

The accelerator data payload is:

```text
4 * B * T
  * (2 * P_agent + P_demand + P_solar + P_heat_pump)
```

bytes. The environment gathers only current values into immutable schema-named
leaves. Agent tariffs are `float32 (A,)`; each device group is exactly
`float32 (N_target,)` for that group. Profiles are never padded to `D`.
Actions and policy-observation rows remain sized by the controllable-device
count `C`.

## 8. Choose storage and splits

- `memory` loads persistent compact `.npy` arrays into host RAM;
- `disk` reads the persistent arrays through read-only mmap;
- `auto` uses memory at or below 512 MiB and mmap above it.

The compact host byte count is:

```text
4 * L
  * (2 * P_agent + P_demand + P_solar + P_heat_pump)
```

The CSVs and manifest remain the source of truth. Their first strict validation
builds a fingerprinted cache entry; unchanged runs skip CSV-row parsing. A
manifest change, required CSV filesystem-identity change, different target
count, different `shared` setting, or runtime schema change builds a new entry.
Every yielded compact batch is still transferred to the accelerator. Cache
hits do not hash entire large files, so close the provider and delete its
`profile_cache_path` if source metadata was deliberately preserved or cache
corruption is suspected. The next load rebuilds the required entry.

The local cache key and the portable dataset identity are separate. Every run
stores the dataset release ID, SHA-256 identity of the manifest plus required
source CSV bytes, exact train/validation/test source episode IDs, and the local
cache key in `dataset.json`. Evaluation accepts a cache rebuilt at another
location when its portable content identity matches; a convenient same-path
cache hit is never used as scientific identity.

Complete episode blocks are split according to `test_prop` and
`validation_prop`. Training-split data alone determines normalization
statistics.

## 9. Run and diagnose

```bash
sageflex train conf/my_experiment.py
```

Evaluation starts from the authoritative run bundle:

```bash
sageflex evaluate runs/<run>
```

The run bundle includes a copy of the config and the exact dataset/split
identity. Evaluation rebuilds a purpose-restricted provider and rejects changed
content before policy application. If the data moved to another machine-local
path, relocate it explicitly without changing its scientific identity:

```bash
sageflex evaluate runs/<run> --data-path /datasets/my_profiles
```

The Python equivalent is
`sageflex.evaluate("runs/<run>", data_path="/datasets/my_profiles")`. Both forms
still require the manifest and portable content fingerprint recorded in
`dataset.json`. See {doc}`../evaluation`.

Common intentional failures include an invalid manifest version or key,
missing group, a `shared` key that does not match configured groups, a missing
declared CSV column, empty IDs, duplicate or non-contiguous timesteps,
misaligned timelines, non-finite values, insufficient IDs, and invalid episode
or split sizes.

There is no default-value substitution, unit conversion, interpolation,
alternate-path lookup, or legacy-data fallback.

The bundled runnable example is documented in
`src/sageflex/data/envs/example_device_data/README.md`.

## Legacy datasets

The v0.1 validator and training-store reader were removed. Convert legacy
datasets before upgrading; the Grain workflow accepts only the compact v0.2
manifest above and does not translate old artifacts automatically.
