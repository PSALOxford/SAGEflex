# Dataset authoring guide

SAGEflex separates two questions:

1. **What data exists?** A reusable directory of time-series profiles.
2. **Who uses each profile?** An experiment config that maps profile IDs to
   agents, devices, and network loads.

This separation means that one verified dataset can be reused with different
agent counts, device layouts, distribution feeders, and transmission cases.

## Start with the guided command

Start from the experiment config that you intend to run. Every config names one
initialized package explicitly; SAGEflex never falls back to a bundled runtime
dataset. For example, `conf/hems/ippo.py` points to `data/hems`, so run:

```console
sageflex init-data --config conf/hems/ippo.py
```

The command resolves top-level `data_path` below repository `data/` and shows
the resulting absolute package location before asking about the timeline. You
do not type or pass a second, potentially inconsistent path.

You may run `sageflex init-data` without a config when authoring a reusable
pool before any experiment exists. It then asks for a subpath below repository
`data/` (for example, `oxford-homes`), but
every later experiment config must still point to that initialized and verified
directory explicitly.

In an interactive terminal, SAGEflex opens a compact sequential UI with its
logo, numbered sections, inline guidance, retryable input errors, transformation
warnings, and a final package table. Redirected or scripted invocations retain
plain text so logs and automation remain stable.

Every free-form question includes an `Example answer:` line. Every finite-choice
question lists all accepted `Options:` and then shows an example. Verification
ends with an explicit green `✓ VERIFICATION PASSED` banner or a red
`✗ VERIFICATION FAILED` banner and a concise reason.

Every prompt explains its accepted answer. You may enter lists such as `1,2,5`,
ranges such as `1-5` or `1--5`, and indexed counts such as `1:100,2:50`. Press
Esc and then Enter to cancel before files are written.

The conversation looks like this:

```text
  _____    _    ____ _____ ____ _
 / ___/   / \  / ___| ____|  _| | _____  __
 \___ \  / _ \| |  _|  _| | |_| |/ _ \ \/ /
  ___) |/ ___ \ |_| | |___|  _| |  __/>  <
 /____//_/   \_\____|_____|_| |_|\___/_/\_\

Reusable Data Setup

1  Package location
Using config.data_path: /project/data/hems

2  Experiment timeline
How many hours are in one episode? Example: 24
> 24

What is your data time resolution in minutes? Example: 15
> 15

How many chronological episodes should this package contain?
> 30

3  Data sources
Do you want to provide any custom agent, device, or network data? [y/N]
Answer no to use all compatible bundled defaults and skip the detailed data menus.
> yes

Provide your own agent-level price data? [y/N]
> no

Which data-backed devices may appear in future experiments?
  0. None
  1. demand
  2. solar
  3. heat_pump
> 1-3

Use bundled default data for all selected device profiles?
Answer yes, no (all custom), or mix.
> mix

Which network-owned fixed-demand profiles should be included?
  0. None
  1. distribution_demand
  2. transmission_demand
> 1,2
```

If you answer `no` to the first data question, SAGEflex selects every
compatible bundled-default group and skips all three detailed menus. If a
configured custom schema has no matching default, it tells you which group
requires user data instead of creating an unusable package.

Compatibility includes actual source values and float32 numerical bounds,
not just column names and units. For example, a custom nonnegative-price
schema cannot use bundled Agile data containing negative prices. Supply your
own price data; SAGEflex does not clip the real defaults to fit your schema.

A package may retain known built-in device or network groups unused by the
current config. `verify-data PATH --config CONFIG` validates those groups with
their built-in schemas and gives the config's custom definitions precedence.
A failed re-verification leaves the last successful certificate intact;
changed files or incompatible definitions still fail the runtime consistency
check. A certificate is replaced only after successful verification.

For the config above, the command creates:

```text
data/hems/
  manifest.json       # machine-readable columns and time resolution
  data-plan.json      # origins, requested duration, and transformations
  README.md           # exact rows, columns, units, bounds, and next command
  agent.csv
  demand.csv
  solar.csv
  heat_pump.csv
  distribution_demand.csv
  transmission_demand.csv
```

Default groups are filled in. User groups contain a header-only template that
you replace with your processed data.

## Schemas come from the model

`init-data` does not maintain a second list of allowed columns. It reads:

- the agent `ProfileSchema` from `AgentSpec`;
- each device `ProfileSchema` from `DeviceSpec.profile_schema`;
- each configured network `ProfileSchema` from the same profile requirement
  definition installed on the network block.

Therefore, a new time-series-backed device must define its schema next to the
device definition. The schema states the group name, signal names, units,
numeric bounds, and optional static scale parameter.

```python
from sageflex.data import ProfileSchema, ProfileSignal
from sageflex.envs import DeviceSpec


FLEXIBLE_LOAD_SCHEMA = ProfileSchema(
    group="flexible_load",
    signals=(
        ProfileSignal(
            "availability",
            "unitless",
            minimum=0.0,
            maximum=1.0,
        ),
    ),
)

FLEXIBLE_LOAD_SPEC = DeviceSpec(
    type_name="flexible_load",
    # block_class, state, constraints, and other physical fields omitted here
    profile_schema=FLEXIBLE_LOAD_SCHEMA,
    ...,
)
```

For a custom environment or device catalog, select the environment class
explicitly and put its immutable `agent_spec` / `device_specs` on the class.
Then use a config selecting that environment as the schema source:

```console
sageflex init-data --config conf/my_custom_env.py
sageflex verify-data data/my-study --config conf/my_custom_env.py
```

The commands resolve the same class-level specs that environment construction
uses. Do not duplicate a new device's schema inside the CLI or a second
callback/configuration layer.

A static device such as a battery does not need a profile schema. A device that
needs external time-series data but omits `profile_schema` receives no generated
data template and cannot receive profile values at runtime. See {doc}`../custom-environment` for
the complete custom-device boundary.

## Agent, device, and network data are different owners

The three owners remain visible:

```text
agent
  import/export prices used at the agent meter

device
  demand shape, solar shape, outdoor temperature, or a custom device signal

network
  fixed feeder or transmission demand that belongs to no agent
```

Network demand is not represented as a fake home or fake device. The exact-size
network profile vector scales the fixed loads in the network power-flow model.
It does not enter an agent observation unless a researcher explicitly adds it.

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

## Understand bundled defaults

The bundled default is a 365-complete-day, 15-minute composite research
library: 20 normalized CLNR residential-load trajectories, one 2025 Octopus
Agile tariff, and one 2023 Oxford solar/weather trajectory. These sources are
**not contemporaneous**. The residential sequence preserves day order but
omits six incomplete source dates within its observation span; use it for
independently reset daily episodes, not chronological state carry. The library
does not represent an observed joint demand-weather-price year. Exact hashes,
selected and omitted dates, transformations, attribution, and source-specific
data terms ship beside the source files in
`src/sageflex/data/envs/realistic_default_data/`.

The 20 demand IDs can support 20 unique demand targets. Price, solar, and
weather each have one regional trajectory and should normally be shared or
sampled with replacement. Duplicating them under new IDs would not create
independent information.

The default's unitless demand/PV shapes are divided by recorded source-period
maxima during dataset preparation. This fixed source transform does not use
statistics fitted by an experiment. Preserving a source's original physical
scale also requires its static scale in the experiment config; choosing a
different `peak_power_kW` defines a different scenario. Any runtime
normalization or learned preprocessing still fits training membership only.

Bundled data is convenient for learning the software, but it still has finite
diversity. `init-data` measures the files instead of assuming a fixed number:

- unique-ID capacity comes from the IDs actually present;
- unique episode count is
  `floor(total_duration / requested_episode_duration)`;
- a resolution mismatch is transformed by deterministic linear interpolation;
- a longer requested horizon repeats the materialized default sequence in
  sequential order.

Interpolation does not create new measurements. Repetition does not create new
independent episodes and can leak temporal patterns between train, validation,
and test. The command prints a prominent warning and asks for confirmation.
These transformations apply only to bundled defaults. User data is never
silently interpolated or repeated.

Default and user groups may be mixed. This is useful for testing one new data
source while retaining bundled prices or weather, but scientific conclusions
then inherit the limitations of every default group.

## Verify before training

After filling the templates, run:

```console
sageflex verify-data data/hems --config conf/hems/ippo.py
```

On success, SAGEflex writes `verification.json`. The certificate is bound to
the manifest, preparation plan, every CSV byte, and the schemas used for
verification. The report states, per group:

```text
shared                    target count is not limited by source count
sample_with_replacement   target count is not limited by source count
unique                    at most N targets for N verified source IDs
```

If any covered file changes, the certificate becomes stale. Training,
evaluation, resume, sweep, and dispatch replay reject missing, stale,
schema-incompatible, resolution-incompatible, or capacity-incompatible data
before JAX compilation. Run `verify-data` again after an intentional edit.

`--config` selects the schemas used to verify the pool; it does not certify
that the pool supports that experiment's assignments. For example, two valid
source IDs pass package verification but cannot serve five `unique` devices.
Experiment construction checks that capacity, plus `dt` and horizon compatibility.

`data-plan.json` is the proof that the directory came through `init-data`.
`verify-data` deliberately rejects a directory without it, including the
bundled CSV source directories under `src/sageflex/data/envs/`. Those files are
starter material consumed by `init-data`, not training-ready packages.

## Map the verified pool in an experiment

The data package does not decide agent count. The experiment does:

```python
data_path = "oxford-homes"  # repository data/oxford-homes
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

## Migration

The current manifest version is `0.3.0`. A v0.2 dataset must add the correct
positive integer `time_axis.interval_seconds` and update `schema_version` to
`0.3.0`. Old Boolean `profile_assignments.shared` configs must be replaced by the
three ownership-aware `assignment` sections and an explicit `assignment_seed`.
