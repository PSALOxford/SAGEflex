# Training

`sageflex train` accepts one Python experiment config. The config is the single
source of truth for the algorithm, environment, physical devices, time-series
paths, and episode length.

```bash
sageflex train conf/ippo_hems_smoke_2node.py
```

There is no runtime path override or automatic data generation. Run commands
from the repository root when using repository-relative paths.

The same entry is available from Python:

```python
import sageflex

config = sageflex.load_config("conf/ippo_hems_smoke_2node.py")
sageflex.train(config)
```

The return value of `sageflex.train` is provisional. Checkpoints, histories,
and figures are currently persisted under `outputs/`; portable run bundles are
a later roadmap phase.

## Minimal configuration

The important data and device fields look like this:

```python
config = dict(
    algorithm="ippo",
    env_name="hems",
    network_name="hems",
    action_type="discrete",
    action_nbins=5,
    seed=42,
    episode_length=96,
    data_storage="auto",
    profile_data={
        "path": "data/my_experiment",
        "shared": {
            "agent": False,
            "demand": False,
            "solar": False,
            "heat_pump": True,
        },
    },
    episodes_per_batch=8,
    test_prop=0.25,
    validation_prop=0.0,
    learning_rate=3e-4,
    num_envstep_per_update=96,
    num_primal_steps=10,
    ppo_epochs=4,
    num_minibatches=1,
    agent_configs=[
        dict(
            agent_name="home_0",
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
                    p_rated=5.6,
                    p_rated_ref=5.6,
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
    ],
)
```

`profile_data` contains exactly the dataset directory `path` and a `shared`
dictionary. That dictionary contains `agent` plus exactly the configured
device types that require time-series data:

- `demand` loads `demand`;
- `solar` loads `solar`;
- `heat_pump` loads `outdoor_temp`;
- `battery` and `gen` load no time-series data.

These are the built-in schemas, not a provider-side whitelist. The build layer
collects the immutable `ProfileSchema` from `AgentSpec` and each selected
`DeviceSpec`, then passes a pure requirements tuple to the data package. The
resolved plan fixes group/signal order, read-only `int32 (N_target,)` source
rows, and read-only `float32 (N_target,)` scales without expanding any
`float32 (B, P_group, T)` episode leaf.

Static parameters such as battery capacity, heat-pump COP, generator limits,
passive-device `peak_power_kW`, and network placement remain in
`agent_configs`. Demand and solar datasets contain unitless normalized shapes
in `[0, 1]`; the environment scales the current value by the corresponding
block peak. Passive devices must not define action, state, or constraint fields.
Every logical agent must own at least one device whose selected `DeviceSpec`
declares `controllable=True`; built-in examples are `battery`, `heat_pump`, and
`gen`.

`data_storage` is exactly `"auto"`, `"memory"`, or `"disk"`. It changes only
the host backing for cached compact arrays. Grain is the episode loader in all
three modes.

`episode_length` must divide the common CSV timeline exactly and equal the
environment horizon. With the default `hours=24` and `dt=0.25`, it is 96.

## Agent and device assignment

Agents and devices are assigned in config order. Source IDs are sorted
lexicographically within each CSV.

- `shared=False` assigns the first `N` source IDs to the `N` configured
  targets. The CSV must contain at least `N` unique IDs.
- `shared=True` assigns the first source ID to every configured target for
  that data group.

Each profile group's sharing choice is independent. `manifest.json` selects
the CSV, ID column, time column, and physical column for every canonical
signal. The runner prints the resolved mapping:

```text
agent data: data/my_experiment/agent.csv
  home_0 -> tariff_0
  home_1 -> tariff_1

demand data: data/my_experiment/demand.csv
  home_0/demand_main -> demand_0
  home_1/demand_main -> demand_1

solar data: data/my_experiment/solar.csv [shared]
  home_0/solar_main -> solar_0
  home_1/solar_main -> solar_0
```

The provider records the ordered agent names and each device's owner, name,
type, selected schema, and canonical float32 profile scale. Environment
construction requires that resolved plan to match `agent_configs` and the
selected device catalog exactly. If either changes, rebuild the provider;
equal agent/device counts are not sufficient.

## Physical and billing semantics

Demand and solar are explicit non-controllable devices:

```text
demand contribution     = +(normalized demand * peak_power_kW)
solar contribution      = -(normalized solar * peak_power_kW)
battery contribution    = actual battery power
heat-pump contribution  = actual heat-pump power
generator contribution  = -actual generation
```

For each logical agent, the environment sums all owned-device contributions
before billing:

```text
agent_net_load = sum(owned device contributions)
energy_cost = max(agent_net_load, 0) * import_price
            - max(-agent_net_load, 0) * export_price
```

The agent tariff is therefore applied once to the net meter flow. Local
degradation, comfort, and generator costs are added separately. A home with a
battery and heat pump needs only one demand device and one solar device unless
the research model deliberately represents several independent passive loads
or generators.

Passive devices do not add action dimensions or policy-observation rows. A
controllable device observes its owning agent's aggregated passive net demand
and tariff.

## Compact array contract

Let:

- `A` be the number of logical agents;
- `D` be the number of all physical devices;
- `C` be the number of controllable devices;
- `P_group` be the number of selected source profiles retained for a group;
- `L` be the aligned timeline length;
- `T = episode_length`;
- `B = episodes_per_batch`.

The stored timeline is NumPy `int64 (L,)`. Every signal array is `float32
(P_group, L)`. A Grain batch leaf is:

```text
batch[group][signal].shape == (B, P_group, T)
batch[group][signal].dtype == float32
```

For the built-in schemas, the groups and leaves are:

```text
agent/import_price
agent/export_price
demand/demand
solar/solar
heat_pump/outdoor_temp    # only when heat pumps are configured
```

Mappings from agents or devices to compact source rows are static metadata
outside the batch. `shared=True` therefore keeps one history rather than
broadcasting it to all targets. At a step, only current values are gathered
into immutable exact-size leaves: tariffs are `float32 (A,)`, while each
device profile group is `float32 (N_target,)`. No profile is padded to `D`.
Policy actions and observation rows remain sized by `C`.

Ignoring model and rollout storage, the accelerator data payload is:

```text
4 * B * T * sum_group(P_group * F_group)
```

bytes, where `F_group` is the exact number of signals in that selected schema.
For the built-in schemas this expands to
`4 * B * T * (2 * P_agent + P_demand + P_solar + P_heat_pump)`.

## Storage and splits

- `"memory"` loads persistent compact `.npy` arrays into host RAM.
- `"disk"` reads persistent compact `.npy` arrays through read-only mmap.
- `"auto"` uses memory at or below 512 MiB and mmap above it.

The compact host byte count is:

```text
4 * L * sum_group(P_group * F_group)
```

bytes; the built-in expansion uses the same terms shown above.

On the first load, strict CSV validation creates an immutable cache entry under
`<dataset>/.sageflex-cache`. Later runs reuse that entry while the manifest,
required CSV file metadata, selected groups, target counts, `shared` settings,
and source units are unchanged. A source change creates a new entry. Generated
cache directories are ignored by Git.

Disk mode lowers steady-state host RAM; it is not accelerator streaming and
does not reduce the transferred batch.

Old fingerprint entries are not selected after their sources change. The
entire `.sageflex-cache` directory is generated data and may be deleted at any
time; the next run rebuilds the required entry from the CSVs.

For fast large-data startup, cache hits trust filesystem identity metadata and
do not hash every byte of the source CSVs or cached arrays. Delete the generated
cache before a run if data was replaced by a tool that deliberately preserves
file identity metadata, or if storage corruption is suspected.

`test_prop` and `validation_prop` split complete episode blocks. Normalization
statistics are fitted from the training split only. Any nonzero held-out
proportion must select at least one complete episode.

## Evaluation

Use the same config as training:

```bash
sageflex evaluate conf/ippo_hems_smoke_2node.py \
  --model outputs/rl/checkpoints/<stem>.msgpack
```

Training and evaluation build different purpose-restricted providers.
Training can access train/validation splits; evaluation can access train/test,
and normalization statistics always come from train.

The legacy `src/train.py` and `src/test.py` files remain thin compatibility
wrappers for one release. New scripts and documentation should use `sageflex`.

## Strict startup failures

Provider construction fails before training for invalid config keys, missing
or unused data-backed device types, missing exact schema columns, invalid
source IDs, duplicate or non-contiguous timesteps, non-finite values,
misaligned CSV timelines, insufficient source IDs, invalid split sizes, or an
episode length that does not divide the timeline.

There is no column guessing, unit conversion, resampling, default signal,
synthetic signal, alternate-path, or legacy-format fallback. See the
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md) for the exact CSV
contract.

## Legacy data tooling

The manifest validator and manifest-based artifact pipeline remain standalone
legacy tooling. `sageflex train` and `sageflex evaluate` do not select or
translate those datasets.
