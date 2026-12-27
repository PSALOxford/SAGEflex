# Prepare your own CSV files

Use one directory per dataset. Each CSV represents one profile group.
The default names follow the component's `ProfileSchema`.

| Component | Example file | Source ID column | Example signal |
|---|---|---|---|
| Agent | `agent.csv` | `agent_id` | `import_price__GBP_per_kWh` |
| Device | `demand.csv` | `device_id` | `demand__unitless` |
| Network | `distribution_demand.csv` | `network_profile_id` | `demand__unitless` |
| Custom EV charger | `charger.csv` | `device_id` | `arrival__h` |

See [EV charging](../tutorials/4_customisation.md) for a custom device.
For other file names or columns, supply a [manifest](../reference/data.md).

## Prepare each CSV

Every source ID is one continuous trajectory. For example:

```text
time_idx,device_id,demand__unitless
0,demand_0,0.70
1,demand_0,0.60
2,demand_0,0.55
0,demand_1,0.84
1,demand_1,0.76
2,demand_1,0.71
```

For every ID:

- `time_idx` is integer, chronological, and has no gaps;
- every signal is numeric, finite, and inside its schema bounds;
- all IDs and all CSV groups use the same complete timeline;
- one row is one environment transition;
- the physical interval is declared by `time_axis.interval_seconds`.

Do not create a new source ID for every episode. Do not shuffle rows inside a
trajectory. SAGEflex splits complete episodes chronologically later.

The filename and column mapping live in `manifest.json`. Signal columns use
`<signal>__<unit>`, for example `outdoor_temp__degC`. SAGEflex does not guess
aliases, units, missing values, or bounds.

## Verify before training

For 15-minute data, run the following command once the folders are ready.

```shell
sageflex verify-data data/train data/test --interval-seconds 900
```

The first check writes `manifest.json` with the file names, signals and
time resolution. For independent daily profiles, add
`--independent-segment-seconds 86400`. When a manifest already exists it
defines the mapping. Update it if you add groups or change the time axis.

Pass `--config conf/maddpg.py` for custom schemas. The EV project verifies
hourly profiles directly in Python.

```python
import sageflex

config = sageflex.load_config("conf/maddpg.py")
for folder in ("data/charging/train", "data/charging/test"):
    sageflex.verify_data(folder, config=config, interval_seconds=3600)
```

Each successful check writes `verification.json`. Verify again after
changing a CSV or a component's signal definition.

## Map the verified pool in an experiment

The data package does not decide agent count. The experiment does:

```python
data_path = "oxford-homes"  # project data/oxford-homes
profile_assignments = {
    "assignment": {
        "agents": "sample_with_replacement",
        "devices": {
            "demand": "sample_with_replacement",
            "solar": "shared",
            "heat_pump": "unique",
        },
        "network": {
            "distribution_demand": "sample_with_replacement",
        },
    },
    "assignment_seed": 1001,
}
```

The modes mean:

- `shared`: every target uses the first sorted source ID;
- `unique`: sorted source IDs map once to targets in config/network order;
- `sample_with_replacement`: one source ID is sampled for every target once
  when the experiment is built.

`sample_with_replacement` does **not** resample at the start of each episode.
The target-to-source mapping stays fixed across the entire dataset timeline and
every episode in the run. `assignment_seed` is separate from learner, split,
validation, and evaluation seeds; exact resume recreates the same mapping.

The three ownership sections must exactly match the schemas required by the
configured agents, devices, and network. A HEMS config uses an empty `network`
dictionary. A transmission-distribution config normally has both distribution
and transmission demand groups.

## Compact runtime shapes

The verified CSV data becomes compact arrays:

| stage | shape | dtype |
|---|---|---|
| one stored signal | `(P_group, L)` | `float32` |
| one episode | `(P_group, T)` | `float32` |
| one Grain batch | `(B, P_group, T)` | `float32` |
| current values after static mapping | `(N_target,)` | `float32` |

Profiles are not padded to the total number of devices. Assignment rows stay
outside episode batches, and the compiled step performs only fixed-shape array
gathers. File I/O, schema lookup, certificate checks, and source-ID sampling
remain host-side build work.
