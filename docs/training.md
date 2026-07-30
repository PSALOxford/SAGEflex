# Training

`src/train.py` accepts one experiment config. The config is the single source of
truth for the algorithm, environment, concrete devices, CSV paths, and episode
length.

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

There is no runtime data-path override or automatic dataset generation. Run
commands from the repository root when using repository-relative CSV paths.

## Minimal configuration

A configuration is a Python file that exposes a `config` dictionary:

```python
# conf/my_experiment.py
config = dict(
    algorithm="ippo",
    network_name="hems",
    action_type="discrete",
    action_nbins=5,
    seed=42,
    episode_length=96,
    data_storage="auto",
    device_data={
        "battery": {
            "path": "data/my_experiment/battery.csv",
            "shared": False,
        },
        "heat_pump": {
            "path": "data/my_experiment/heat_pump.csv",
            "shared": True,
        },
    },
    episodes_per_batch=8,
    test_prop=0.25,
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
            ],
        ),
    ],
)
```

`device_data` must contain exactly the device types used by `agent_configs`.
Each entry must contain exactly `path` and the Boolean `shared`. Static device
parameters such as battery capacity, heat-pump COP, generator limits, and
network placement remain in `agent_configs`; they are never inferred from CSV.

`data_storage` must be exactly `"auto"`, `"memory"`, or `"disk"`. It changes
only how the provider stores the validated compact arrays. Grain is the single
episode iterator in all three cases.

`episode_length` must be positive, divide the number of CSV timesteps exactly,
and equal the environment horizon. With the default `hours=24` and `dt=0.25`,
the environment horizon is 96. If you change it, set the environment parameters
explicitly:

```python
episode_length=48,
env_kwargs={"hours": 24, "dt": 0.5},
```

The CSV timeline determines the number of complete episodes; there is no
separate dataset-size setting. `test_prop` and `validation_prop` split those
episodes after loading. Any nonzero split proportion must select at least one
complete episode.

## Device ordering and data assignment

The global concrete-device axis is deterministic:

1. iterate `agent_configs` in list order;
2. within each agent, iterate `devices` in list order.

For each device type, CSV `device_id` values are sorted lexicographically.

- `shared=False` assigns the first `N` sorted IDs to the `N` configured devices
  of that type. The CSV must contain at least `N` unique IDs.
- `shared=True` assigns the first sorted ID to every configured device of that
  type.

Assignment is per type. Sharing the battery CSV does not also share the
heat-pump CSV. The runner prints the resolved mapping before constructing the
environment:

```text
battery data: data/my_experiment/battery.csv
  home_0/battery_main -> battery_0
  home_1/battery_main -> battery_1

heat_pump data: data/my_experiment/heat_pump.csv [shared]
  home_0/heat_pump_main -> hp_0
  home_1/heat_pump_main -> hp_0
```

## Demand, solar, and tariff semantics

`demand__kW` and `solar__kW` belong to one concrete device profile. At every
step, each device contributes its own

```text
demand - solar + controllable device power
```

to its logical agent. The environment then sums all concrete-device
contributions owned by that agent.

This means copying a whole-home demand or solar profile onto both a battery and
a heat pump counts it twice. For a whole-home baseline, either:

- put the full baseline on one concrete device and use zeros in the required
  demand/solar columns for the other devices; or
- partition the baseline deliberately across the devices.

`shared=True` repeats a profile and therefore also repeats its demand and solar
contribution. Use it only when that is the intended physical model.

Each concrete device's net load is billed with that device profile's
`import_price__GBP_per_kWh` and `export_price__GBP_per_kWh`; the resulting
device costs are then summed to agent order. No device's tariff row is ignored.
For a conventional single-tariff home, put the same tariff series on all
devices owned by that agent. A custom environment can replace this accounting
rule when household-level net metering is required.

## Compact runtime array contract

Let:

- `L` be the total number of aligned CSV timesteps;
- `D` be the total number of concrete devices;
- `P_type` be the number of selected source profiles retained for one type;
- `T = episode_length`;
- `B = episodes_per_batch`.

The shared timeline has shape `(L,)` and dtype `int64`. Signal arrays are
stored by device type and source profile instead of being expanded to the
global concrete-device axis. A Grain batch leaf has the contract:

```text
batch[device_type][signal].shape == (B, P_type, T)
batch[device_type][signal].dtype == float32
```

Battery and generator profiles contain `import_price`, `export_price`,
`demand`, and `solar`. Heat-pump profiles contain those four signals plus
`outdoor_temp`. Battery and generator branches therefore have no temperature
leaf and no temperature padding.

With `shared=False`, `P_type` equals the number of configured devices of that
type. With `shared=True`, `P_type` is one. The provider keeps the
profile-to-device mapping as metadata outside the Grain batch, so it is not
repeated along the batch axis.

At each environment step, only the current compact slices are gathered and
scattered into transient `(D,)` concrete-device vectors. Environment state
stores current values and physical state, not `(D, T)` episode histories.
Consequently compact batching avoids duplicate histories on the accelerator;
the temporary per-step scatter does not recreate padded histories.

Ignoring model parameters and rollout intermediates, the compact episode-data
payload placed on the accelerator is:

```text
4 * B * T * (4 * (P_battery + P_gen) + 5 * P_heat_pump) bytes
```

It has no `5 * D` padded feature rectangle. `shared=True` reduces the
corresponding `P_type` to one without broadcasting the profile in the batch.
The leading batch axis is still real accelerator input: when
`episodes_per_batch` exceeds a split's episode count, the provider shuffles the
split once when its iterator starts and Grain repeats that permutation to fill
`B`. Every split episode is used before the permutation repeats. These rows are
parallel-environment samples, not device or feature padding, so choose
`episodes_per_batch` to fit the accelerator budget.

Grain batches the finite episode source before starting its threaded iterator,
so the prefetched record is one complete compact batch. This keeps host data
preparation overlapped with accelerator work and avoids per-episode stalls
between PPO updates.

## Storage selection

`data_storage` is a provider decision, not a choice of data loader:

- `"memory"` stores the compact source arrays as NumPy arrays.
- `"disk"` stores them in a provider-owned operating-system temporary
  directory and reads them through memory mapping.
- `"auto"` compares the compact signal size with a fixed 512 MiB threshold;
  512 MiB or less uses memory, and a larger dataset uses disk.

The compact byte count is the sum of the selected type/signal arrays, not
`5 * D * L`. For the built-in device types it is:

```text
4 * L * (4 * (P_battery + P_gen) + 5 * P_heat_pump)
```

The leading `4` is the number of bytes in `float32`. The runner labels these
separately as `host_compact` and `accelerator_batch`. Disk mode changes only
the steady-state host backing; every yielded compact batch is still transferred
to the accelerator in full.

The Grain iterator prefetches one complete host batch. While that batch is
being consumed, host conversion and transfer can transiently retain another
batch-sized buffer. Allow a few times `accelerator_batch` as host working
memory in addition to `host_compact`; disk mode does not remove this batching
workspace.

CSV validation and conversion currently happen before the temporary memory
maps are created. Disk mode therefore lowers steady-state host RAM use, but it
does not cap peak host RAM during provider startup. It is not accelerator
streaming and does not reduce `accelerator_batch`.

Disk storage is temporary and owned by the provider. There is no cache path in
the experiment config, no persistent artifact to prepare, and no manifest to
author. Failure to create or read the temporary storage is an error; it does
not fall back to memory.

## Algorithms and constraints

`algorithm="ippo"` selects the independent PPO trainer.
`algorithm="primal_dual_marl"` selects the constrained trainer; set
`policy_variant` to `"ippo"`, `"mappo_homo"`, or `"mappo_het"`.

IPPO and fixed-mode primal-dual experiments use `constraint_coeffs`:

```python
constraint_coeffs={
    "soc_step": 50.0,
    "soc_end": 50.0,
    "temp_step": 50.0,
    "temp_end": 50.0,
    "gen_ramp": 0.0,
    "substation": 50.0,
},
```

Dual mode uses per-constraint learning rates:

```python
constraint_lrs={
    "soc_step": 150.0,
    "soc_end": 150.0,
    "temp_step": 150.0,
    "temp_end": 150.0,
    "gen_ramp": 150.0,
    "voltage": 0.0,
},
```

## Evaluation

Use the same config used for training:

```bash
uv run src/test.py \
  --config conf/ippo_hems_smoke_2node.py \
  --model outputs/rl/checkpoints/<stem>.msgpack
```

To evaluate randomly initialised parameters:

```bash
uv run src/test.py \
  --config conf/ippo_hems_smoke_2node.py \
  --force_random_policy
```

Select a test episode for the rollout plot with `--data-idx`:

```bash
uv run src/test.py \
  --config conf/ippo_hems_smoke_2node.py \
  --data-idx 1 \
  --force_random_policy
```

Training writes checkpoints, result JSON, and figures under
`outputs/<algorithm_dir>/`.

## Strict startup failures

Provider construction fails before training if, among other cases:

- `device_data` has a missing or unused device type;
- an entry contains keys other than `path` and `shared`;
- `data_storage` is not `auto`, `memory`, or `disk`;
- a path is not an existing `.csv` file;
- a required, exact unit-bearing column is absent;
- a selected ID has duplicate, non-integer, non-contiguous, or misaligned
  `time_idx` values;
- a selected signal is non-numeric, NaN, or infinite;
- `shared=False` has too few unique IDs;
- type CSVs do not have the same timeline;
- the total timestep count is not divisible by `episode_length`;
- a nonzero split proportion produces zero complete episodes;
- provider and environment device counts or episode lengths differ.

There is no column-name guessing, unit conversion, timeline intersection,
resampling, synthetic signal generation, or legacy-format fallback.

See [Dataset Authoring Guide](tutorials/06_dataset_authoring.md) for the exact
CSV schemas.

## Legacy data tooling

The manifest validator, preprocessing modules, and manifest-based
training-store reader remain in the source tree for standalone legacy artifact
work. The normal Grain runtime in `src/train.py` and `src/test.py` does not
select them and does not translate manifest datasets into `device_data`.
