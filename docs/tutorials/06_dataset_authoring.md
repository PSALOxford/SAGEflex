# Dataset authoring guide

SAGEflex uses one long-form CSV per concrete device type. The experiment config
names each file and controls how its source profiles are assigned to concrete
devices.

The normal workflow has no manifest, signal-mapping file, preprocessing
pipeline, or runtime fallback:

```text
agent_configs + device_data + episode_length + data_storage
                         |
                         v
                strict CSV validation
                         |
                         v
          compact per-type source-profile arrays
                         |
                         v
                 Grain episode batches
                         |
                         v
                    train or test
```

## 1. Create one file per used device type

A typical directory is:

```text
my_device_data/
  battery.csv
  heat_pump.csv
  gen.csv
```

Create only the types used by your experiment. The config must not omit a used
type or include an unused type.

Every CSV is long-form: each row identifies one source profile and one
timestep. `time_idx` and `device_id` are always required.

### Exact schemas

Column names are case-sensitive and encode the required units.

| device type | exact required columns |
|---|---|
| `battery` | `time_idx`, `device_id`, `import_price__GBP_per_kWh`, `export_price__GBP_per_kWh`, `demand__kW`, `solar__kW` |
| `heat_pump` | `time_idx`, `device_id`, `import_price__GBP_per_kWh`, `export_price__GBP_per_kWh`, `demand__kW`, `solar__kW`, `outdoor_temp__degC` |
| `gen` | `time_idx`, `device_id`, `import_price__GBP_per_kWh`, `export_price__GBP_per_kWh`, `demand__kW`, `solar__kW` |

SAGEflex does not strip unit text, guess aliases, or convert units. For example,
`demand__MW` is a missing-column error, not a value to be converted.

A minimal battery file with two source profiles begins:

```text
time_idx,device_id,import_price__GBP_per_kWh,export_price__GBP_per_kWh,demand__kW,solar__kW
0,battery_0,0.20,0.05,1.4,0.0
1,battery_0,0.18,0.05,1.2,0.1
0,battery_1,0.20,0.05,2.1,0.0
1,battery_1,0.18,0.05,1.9,0.2
```

Rows may be interleaved. The loader sorts each selected profile by `time_idx`.

## 2. Make the timeline training-ready

For every selected `device_id`:

- `time_idx` must be numeric integers;
- there must be exactly one row per timestep;
- the sorted values must be contiguous with step 1;
- every selected ID must have the same complete timeline.

All configured type CSVs must have that same timeline. Values in required
signal columns must be numeric and finite.

If the common timeline has length `L`, then:

```text
L >= episode_length
L % episode_length == 0
```

Episodes are non-overlapping consecutive windows of length `episode_length`.
Resample, align, clean, and convert units before writing the CSV. The runtime
does none of those operations.

## 3. Configure paths and sharing

Add `episode_length` and one `device_data` entry per used type:

```python
config = dict(
    episode_length=96,
    data_storage="auto",
    device_data={
        "battery": {
            "path": "data/my_device_data/battery.csv",
            "shared": False,
        },
        "heat_pump": {
            "path": "data/my_device_data/heat_pump.csv",
            "shared": True,
        },
    },
    agent_configs=[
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
            ],
        ),
        dict(
            agent_name="home_1",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=9.0,
                    max_power=4.0,
                    end_soc_target=4.5,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=4.0,
                    p_rated_ref=4.0,
                    c_th=2.1,
                    r_th=5.2,
                    cop=2.2,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
            ],
        ),
    ],
)
```

Paths are passed directly to `Path`. Repository configs use paths relative to
the repository root, so run them from that directory. An entry must contain
exactly `path` and a Boolean `shared`.

Static physical parameters stay in `agent_configs`. CSVs contain only the
time-varying fields declared in the table above.

`data_storage` must be `"auto"`, `"memory"`, or `"disk"`. It does not select a
different loader: Grain is used in every case.

## 4. Understand deterministic assignment

The global concrete-device order follows the config:

```text
home_0/battery_main       global index 0
home_0/heat_pump_main     global index 1
home_1/battery_main       global index 2
home_1/heat_pump_main     global index 3
```

Within each type, source `device_id` strings are sorted lexicographically.

For `shared=False`, the first `N` sorted IDs are assigned to the `N` config
devices of that type in their global relative order:

```text
battery IDs in CSV: battery_2, battery_0, battery_1
sorted IDs:         battery_0, battery_1, battery_2

home_0/battery_main -> battery_0
home_1/battery_main -> battery_1
```

The CSV may contain extra IDs; IDs after the first `N` are not selected.
Fewer than `N` IDs is an error.

For `shared=True`, every config device of that type uses the first sorted ID:

```text
home_0/heat_pump_main -> hp_0
home_1/heat_pump_main -> hp_0
```

The selected `hp_0` trajectory is stored once. A small mapping outside the
Grain batch points both configured heat pumps to compact profile index zero.
The runner prints the complete assignment. Check it before a long experiment.

## 5. Model demand, solar, and prices correctly

Demand and solar are not automatically shared at the home level. Each concrete
device contributes its own `demand__kW - solar__kW` plus its controllable power,
and the environment sums all devices owned by a logical agent.

If one home owns a battery and a heat pump, placing the full home demand in
both CSV profiles doubles that demand. Use one of these explicit models:

- store the whole-home baseline on one device and zeros on the other;
- partition the baseline between devices;
- repeat it only when repeated physical loads are intended.

The same rule applies to solar. Compact storage does not change this physical
meaning: `shared=True` stores the source trajectory once, but applies its
demand, solar, and prices to every mapped concrete device.

Import/export energy is billed per concrete device using that device profile's
tariff, and device costs are then summed to logical-agent order. Every tariff
row is therefore used. Keep tariff series identical across an agent's devices
when they share one retail tariff.

## 6. Know the compact array contract

Let `D` be the total number of config devices, `L` the total timesteps,
`T = episode_length`, `B = episodes_per_batch`, and `P_type` the number of
selected source profiles retained for one device type.

| stage | shape | dtype |
|---|---|---|
| shared timeline | `(L,)` | NumPy `int64` |
| stored type/signal profiles | `(P_type, L)` | NumPy `float32` or memory-mapped `float32` |
| one type/signal episode | `(P_type, T)` | NumPy `float32` |
| one Grain batch leaf | `(B, P_type, T)` | `float32` |

The outer batch is keyed by device type. Battery and generator branches contain
`import_price`, `export_price`, `demand`, and `solar`. The heat-pump branch
contains those signals plus `outdoor_temp`. There is no temperature leaf or
temperature padding for battery and generator profiles.

With `shared=False`, `P_type` is the configured device count for that type.
With `shared=True`, `P_type` is one. Profile-to-device mapping metadata is not
included in the batch and therefore is not repeated along `B`.

At one environment step, current compact values are temporarily mapped into
the global concrete-device order as `(D,)` arrays. State keeps those current
values and physical state only; it does not carry full histories through JAX
`vmap` or `scan`.

The accelerator episode-data payload is therefore:

```text
4 * B * T * (4 * (P_battery + P_gen) + 5 * P_heat_pump) bytes
```

There is no padded `(B, D, T, 5)` data tensor. This formula excludes model
parameters and rollout intermediates, which depend on the selected algorithm.
If `episodes_per_batch` is larger than the selected split, Grain repeats
the iterator's shuffled episode order to fill the batch. Every split episode
appears before that order repeats. Those repeated `B` rows are real parallel-
environment inputs rather than device/feature padding; lower
`episodes_per_batch` when accelerator memory is the limiting resource.

## 7. Choose storage

All storage modes produce the same compact Grain batch:

- `memory` keeps the compact arrays in host RAM;
- `disk` uses provider-owned temporary memory-mapped files;
- `auto` uses memory for a compact signal size of 512 MiB or less and disk
  above that threshold.

For the built-in types, the compact signal byte count is:

```text
4 * L * (4 * (P_battery + P_gen) + 5 * P_heat_pump)
```

The runner prints `host_compact`, `accelerator_batch`, and resolved storage.
Disk mode changes only steady-state host backing; the complete compact batch
is transferred to the accelerator in every mode. CSV parsing and validation
precede memory-map creation, so disk mode does not bound peak host RAM during
provider startup.

Disk files live in an operating-system temporary directory owned by the
provider. They are not persistent dataset artifacts, have no user-facing path,
and require no manifest or preparation command.

## 8. Run the experiment

The normal runner performs all structural and numeric validation before it
creates the trainer:

```bash
uv run src/train.py --config conf/my_experiment.py
```

Evaluation reloads the same config and therefore reproduces the same source-ID
mapping:

```bash
uv run src/test.py \
  --config conf/my_experiment.py \
  --model outputs/rl/checkpoints/<stem>.msgpack
```

Start with the repository example:

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

Its CSV files and assignments are described in
`src/sageflex/data/envs/example_device_data/README.md`.

## 9. Diagnose strict failures

Common failures are intentional:

- missing or unused device type in `device_data`;
- non-Boolean `shared`;
- invalid `data_storage`;
- missing file or non-CSV path;
- missing exact unit-bearing column;
- empty or duplicate `device_id`/`time_idx` pair;
- non-integer or non-contiguous timeline;
- different timelines across selected IDs or device types;
- non-numeric, NaN, or infinite values;
- too few IDs for `shared=False`;
- timestep count not divisible by `episode_length`;
- nonzero test or validation proportion producing zero complete episodes;
- config episode length different from the environment horizon.

Fix the named config entry or source CSV. There is no manifest lookup,
default-value substitution, timeline intersection, interpolation, unit
conversion, or legacy-data fallback.

## Legacy tooling

The manifest schemas, standalone validator, preprocessing pipeline, and old
manifest-based training-store reader describe the previous dataset format.
They remain for standalone legacy artifact work but are not consumed by the
normal Grain-backed train/test workflow.
