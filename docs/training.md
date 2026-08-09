# Training

`sageflex train` accepts one Python experiment config. The config is immutable
experiment intent: algorithm, environment, physical devices, time-series data,
seeds, split policy, and runner cadence all resolve before training starts.

```bash
sageflex init-data --config conf/hems/ippo_smoke_2node.py
sageflex verify-data data/hems --config conf/hems/ippo_smoke_2node.py
sageflex train conf/hems/ippo_smoke_2node.py
```

The first command creates the exact directory declared by
`config.data_path`; the second binds its contents to a passed
certificate. There is no training-time path override, automatic generation, or
implicit default dataset. The value is only a subpath below the repository
`data/` directory, so `data_path="hems"` always resolves to `data/hems`.
Absolute paths, a repeated `data/` prefix, and parent traversal are rejected.

The final console line identifies the authoritative run bundle:

```text
Training completed: 1/1 updates in 1.23s
Run bundle: /work/SAGEflex/runs/20260801T120000.000000Z_ippo_hems
```

Keep that directory. Evaluation, resume, provenance inspection, and optional
tracking sync all start from it; users do not guess a checkpoint filename.

The same entry is available from Python:

```python
import sageflex

config = sageflex.load_config("conf/hems/ippo_smoke_2node.py")
result = sageflex.train(config)
print(result.run_dir)
```

`result.run_dir` is a `pathlib.Path`. The compact return value also reports the
completed update count, final metric summary, and whether the run was
interrupted. The run directory, rather than that in-memory value, is the source
of truth.

## Run bundles and exact resume

A run is created atomically under `run_root` (default `runs`) and has a
versioned, self-describing layout:

```text
runs/<timestamp>_<run_name>/
  config.py                 copied reconstructable Python config
  resolved_config.json      immutable resolved experiment intent
  metadata.json             schema versions, identities, shapes, seeds, timings
  dataset.json              portable dataset identity and split episode IDs
  source.json               Git-checkout/package and callable provenance
  source.patch              tracked dirty patch, when present
  local_source/             selectively copied config-local Python modules
  metrics.jsonl             common train/validation/test metric records
  selection.json            policy-selection rule and selected policy path
  tracking.json             mirror state and ordered pending W&B calls
  checkpoints/              atomic resumable learner snapshots
  policies/                 inference-only selected/final policies
  figures/                  optional generated figures
  evaluations/              immutable reports keyed by evaluation protocol ID
  evaluation.json           convenient copy of the latest evaluation report
```

The resolved config, environment and shape contracts, train-fitted
normalization, portable dataset content identity, algorithm, and source
provenance form the compatibility identity. A source record identifies either
one Git commit plus the exact dirty tracked patch, or one installed package
version plus package-tree digest. Opening a run validates its JSON schemas,
fingerprints, copied config hash, and applicable source payload before model
application.

Config-local imported modules are copied selectively into `local_source/`,
including tracked sibling helpers whose import root would otherwise be lost
when `config.py` moves into the run directory. The bundle records and validates
the exact file set and hashes; it does not archive the repository or dataset.
Closures, lambdas, generated callables, and other logic without a stable source
identity are recorded with an exact non-reconstructable reason. Ordinary local
research runs may retain that marker, while benchmark/reference workflows must
require reconstructable source and portable data.

Resume an interrupted run with the same config source and run directory:

```bash
sageflex train conf/hems/ippo_smoke_2node.py --resume runs/<run>
```

Python uses the same path:

```python
config = sageflex.load_config("conf/hems/ippo_smoke_2node.py")
result = sageflex.train(config, resume_from="runs/<run>")
```

A resume checkpoint contains the complete learner/optimizer/dual state, all
algorithm RNG state, update and sample counters, schedules, training-only
normalization, and the deterministic scenario order/cursor. Publication uses a
temporary file followed by an atomic rename. A new run directory is not exposed
until its update-0 metric and resumable checkpoint both exist, so a hard crash
cannot leave a published-but-unresumable shell. On resume, metrics newer than
the restored checkpoint are removed; a truncated final JSONL fragment is ignored.
An incompatible algorithm, environment/layout shape, config, source, dataset,
or normalization identity fails before learner bytes are applied.

`chunk_updates` controls how many learner updates run before normal host-side
logging. Chunk metrics are reduced on the device and transferred once at the
boundary. Checkpoint and validation cadences are measured in whole chunks.
Set `debug_per_update=True` only for interactive diagnosis: it deliberately
adds one host synchronization per update.

Every Python config must state its policy-selection intent explicitly.
`selection_strategy="validation"` requires a positive `validation_prop` and a
non-empty tuple of unique `validation_seeds`. SAGEflex evaluates the initial
update-0 policy and every configured validation boundary, writes one metric row
per seed, and applies the rule fixed by `constraint_regime`. Soft-constrained
RL maximizes equal-seed-mean episode return. Hard-constrained RL first requires
the worst validation-seed accumulated normalized constraint violation to be at
most `feasibility_tolerance`, then minimizes equal-seed-mean economic cost; if
no policy is feasible, it minimizes worst-seed violation before cost. The
terminal reports every boundary and whether the best policy was updated or
kept. Validation does not stop training early.
Every seed traverses the same fixed validation episodes in chronological order;
seeds affect environment resets, not data membership or ordering.

`selection_strategy="final"` is the deliberate no-validation mode. It requires
`validation_prop=0` and empty `validation_seeds`, then publishes the final
training policy. SAGEflex never silently changes a validation-selected run into
this mode. It is appropriate for smoke tests and a final fit whose model
selection protocol has already been locked externally.

Each metric row's `wall_time_seconds` is the duration of the operation that
produced that row: initial compilation/warmup, one training chunk, or one
evaluation. Cumulative learner, validation-including-compilation, orchestration,
and end-to-end times live under `metadata.json` with explicit names.

## Minimal configuration

The important data and device fields look like this:

```python
config = dict(
    # Required initialized package: repository data/my_experiment.
    data_path="my_experiment",
    algorithm="ippo",
    env_name="hems",
    network_name="hems",
    action_type="discrete",
    action_nbins=5,
    seed=42,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,  # 15 minutes; episode_length resolves to 96
    data_storage="auto",
    profile_data={
        "assignment": {
            "agents": "unique",
            "devices": {
                "demand": "unique",
                "solar": "unique",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 42,
    },
    num_parallel_envs=8,  # eight environment instances step simultaneously
    test_prop=0.25,
    validation_prop=0.125,
    learning_rate=3e-4,
    num_envstep_per_update=96,
    num_primal_steps=10,
    ppo_epochs=4,
    num_minibatches=1,
    chunk_updates=10,
    checkpoint_every_chunks=1,
    validation_every_chunks=1,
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

`data_path` identifies the verified package. `profile_data` contains three
ownership-aware `assignment` sections and an `assignment_seed`. The device section contains
exactly the configured device types that require time-series data:

- `demand` loads `demand`;
- `solar` loads `solar`;
- `heat_pump` loads `outdoor_temp`;
- `battery` and `gen` load no time-series data.

The agent section is one mode string. The network section is empty for HEMS,
contains `distribution_demand` for DistNet, and contains both distribution and
transmission demand for TransDistNet.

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

Config files declare only the physical `hours` and `dt`. SAGEflex requires
`hours / dt` to be an exact positive integer and stores that derived value as
the resolved `episode_length`. The derived value must divide the common CSV
timeline exactly; for `hours=24` and `dt=0.25`, it is 96.
The manifest also declares `time_axis.interval_seconds`; environment
construction requires `interval_seconds / 3600 == dt`. The source-coordinate
`time_axis.step` still controls continuity checks and does not replace this
physical duration.

## Agent and device assignment

Agents and devices are assigned in config order. Source IDs are sorted
lexicographically within each CSV.

- `unique` assigns the first `N` source IDs to the `N` configured targets. The
  CSV must contain at least `N` unique IDs.
- `shared` assigns the first source ID to every configured target.
- `sample_with_replacement` samples one source row per target from the whole
  verified pool, once for the complete run.

Each profile group's assignment is independent. `assignment_seed` fixes only
replacement mappings; it never remaps targets per episode. `manifest.json` selects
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
energy_cost = (max(agent_net_load, 0) * import_price
             - max(-agent_net_load, 0) * export_price) * dt_hours
```

The agent tariff is therefore applied once to the net meter flow. Local
degradation, comfort, and generator costs are added separately. A home with a
battery and heat pump needs only one demand device and one solar device unless
the research model deliberately represents several independent passive loads
or generators. Multiplying price in GBP/kWh by power in kW and the step duration
in hours yields GBP per step.

Passive devices do not add action dimensions or policy-observation rows. A
controllable device observes its owning agent's aggregated passive net demand
and tariff.

## Compact array contract

`num_parallel_envs` is the vectorized execution width, not a transition-count
threshold. One learner update runs all `B` environments for the configured
rollout length `T`, collects exactly `B * T` transitions, and then enters that
algorithm's update phase.

Let:

- `A` be the number of logical agents;
- `D` be the number of all physical devices;
- `C` be the number of controllable devices;
- `P_group` be the number of selected source profiles retained for a group;
- `L` be the aligned timeline length;
- `T = episode_length`;
- `B = num_parallel_envs`.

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

Mappings from agents, devices, or network loads to compact source rows are
static metadata outside the batch. `shared` therefore keeps one history rather than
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

On the first load, strict CSV validation creates an immutable entry in the
operating system's versioned SAGEflex user-cache directory. On Linux this is
normally `~/.cache/sageflex/profiles/4`; macOS and Windows locations follow
`platformdirs`. The dataset and installed package remain read-only. Later runs
reuse the entry while the manifest, required CSV file metadata, selected groups,
target counts, `shared` settings, and source units are unchanged. A source
change creates a new entry.

Disk mode lowers steady-state host RAM; it is not accelerator streaming and
does not reduce the transferred batch.

Old fingerprint entries are not selected after their sources change. The
provider exposes the selected entry as `profile_cache_path`; that generated
entry may be deleted after closing the provider, and the next run rebuilds it
from the CSVs.

For fast large-data startup, cache hits trust filesystem identity metadata and
do not hash every byte of the source CSVs or cached arrays. Delete the selected
`profile_cache_path` before a run if data was replaced by a tool that
deliberately preserves file identity metadata, or if storage corruption is
suspected.

`test_prop` and `validation_prop` split complete episode blocks in time order;
membership is never shuffled. Training receives the earliest blocks,
validation receives the contiguous blocks immediately after training, and test
receives the latest blocks. Thus, when test is configured, validation is the
tail of the pre-test period and test remains the final unseen horizon.
`split_seed` affects only the training iterator's episode order, not split
membership. Normalization statistics are fitted from the training prefix only,
and the run records exact episode IDs. Resume and evaluation accept only those
same chronological split-ID lists from `dataset.json`.

With `selection_strategy="validation"`, the runner evaluates update zero and
then every `validation_every_chunks` chunks using all declared
`validation_seeds`. The algorithm name identifies both policy and constraint
method:

| `algorithm` | critic | constraints |
|---|---|---|
| `ippo` | local observation | fixed `constraint_coeffs` |
| `mappo` | centralized input | fixed `constraint_coeffs` |
| `prdl-ippo` | local observation | learned `constraint_lrs` |
| `prdl-mappo` | centralized input | learned `constraint_lrs` |
| `qmix` | monotonic global-state mixer | fixed `constraint_coeffs` |
| `prdl-qmix` | monotonic global-state mixer | learned `constraint_lrs` |

The algorithm registry derives `constraint_regime`: non-`prdl` names are
`soft`, while `prdl-*` names are `hard`. Config files must not repeat or
override it. Hard runs still declare a finite non-negative
`feasibility_tolerance` and use
feasibility-first cost selection. `selection.json` records the exact method,
regime, evidence, seeds, update, and policy path.

All PPO and QMIX entries require
`num_envstep_per_update == episode_length`. Each update starts a fresh scenario,
so a shorter rollout would repeatedly train on only a time-series prefix. PPO
logs shaped episode return, physical cost, normalized constraint violation,
actor and critic loss, entropy, approximate KL, and clip fraction. QMIX logs
the same scientific outcomes plus TD loss, mixed Q value, epsilon, and replay
size. The
`prdl-*` entries also log one multiplier per named constraint.

IPPO and MAPPO keep heterogeneous observations and actions exact-size. Agents
enter one execution batch only when observation shape, action specification,
and MLP architecture match. Physical device type does not decide this layout,
and one group is never padded to another size.

Parameters remain independent by default. To share compatible neural
parameters explicitly, map the participating agent names to the same label:

```python
agent_parameter_groups={
    "home_0": "shared_home_policy",
    "home_1": "shared_home_policy",
}
```

Unlisted agents each retain their own parameter set, even when their tensor
shapes match another agent. One label cannot span incompatible execution
signatures. SAGEflex can verify tensor compatibility but cannot infer that two
equally shaped observation or action positions have the same scientific
meaning; that claim belongs to the experiment configuration.

MAPPO actors still receive only local observations. Choose the value-function
information set explicitly:

```python
critic_input_mode="joint_obs_plus_local"
# c_i = concat(o_1, ..., o_A, o_i)

critic_input_mode="global_state_plus_local"
# c_i = concat(global_state, o_i)
```

Repeating `o_i` makes the first input agent-specific; it is not a guaranteed
unique agent ID unless `o_i` contains identifying information. Built-in grid
environments currently expose concatenated local observations as their global
observation, so these two modes can contain the same numbers there. A custom
environment may expose a more compact centralized state through that public
boundary.

Complete local comparison configs are provided as `conf/hems/ippo_500.py`,
`conf/hems/mappo_500.py`, `conf/hems/prdl_ippo_500.py`, and
`conf/hems/prdl_mappo_500.py`. All four disable remote tracking and retain the
full 500-update HEMS budget. The two `prdl-*` configs use 20 dual iterations
with 25 policy updates between multiplier updates.

For discrete cooperative control, `conf/hems/qmix.py` and
`conf/hems/prdl_qmix.py` provide complete 500-update runs. Each home's
multi-device categorical vector is represented internally as one bounded local
joint action; it is decoded back to the environment's exact action shape before
stepping. The mixer consumes the public global observation only during
training, while evaluation acts from each local observation. These configs
share local Q-network parameters across the three compatible homes explicitly.

The learner applies `tanh` to local observations and the mixer state before
the neural layers. This is important for grid observations: terminal urgency
can grow near the episode boundary, and an unbounded value would otherwise be
multiplied through both mixer hypernetworks. The Bellman update uses Huber
loss and small output initialization to keep `Q_tot` on the same numerical
scale as the team return.

`n_step` controls temporal credit assignment in replay. The shipped HEMS
configuration uses eight steps so battery dispatch and terminal urgency are
not learned only through a chain of 96 separate one-step target updates. An
episode boundary always stops both reward accumulation and bootstrapping.

QMIX resume checkpoints include the replay buffer and are therefore much
larger than policy-only artifacts. The complete HEMS configs log and validate
every 50 updates but save resumable state every 100 updates. Reducing that
checkpoint interval can spend more wall time copying and serializing replay
than running the learner itself; policy selection artifacts remain small and
are still written whenever validation improves.

QMIX is currently feed-forward. Replay samples individual transitions; there
is no recurrent hidden state, sequence replay, or burn-in. `max_joint_actions`
is an explicit guard because a local action table grows as the product of its
component cardinalities.

With `selection_strategy="final"`, `validation_prop=0`, and empty
`validation_seeds`, selection is explicitly the final training policy; the
runner never substitutes test data as validation.

## Evaluation

Pass the run bundle, not a config and guessed policy path:

```bash
sageflex evaluate runs/<run>
```

See {doc}`evaluation` for multi-seed reports, independent versus chronological
state semantics, stochastic evaluation, and compatibility requirements.

Training and evaluation build different purpose-restricted runtimes. Training
can access train/validation splits; evaluation can access train/test, and
normalization statistics always come from train.

The installed `sageflex` command is the only training and evaluation entry
path; there are no parallel script wrappers.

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

## Legacy datasets

The v0.1 `artifacts.manifest.json` validator and training-store converter were
removed. Compact v0.2 manifests are also rejected because they lack a physical
sampling interval. `sageflex train` and `sageflex evaluate` accept only the
compact v0.3 `manifest.json` contract and do not guess or translate older data.
