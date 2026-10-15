---
orphan: true
---

# Custom environments

This guide describes the research-facing contract for custom SAGEflex
environments. Grid-control research normally subclasses `GridEnv`, which shows
the complete shared RL formulation in one file. `SAGEflexBase` is the lower
execution/tool layer for a genuinely non-grid problem. Do not reimplement
public `reset` and `step` unless the runtime protocol itself is the research
subject.

Data is validated and loaded before environment construction. Environments
consume episode batches and must not open, resample, repair, or reinterpret
CSV files.

Start with
[Tutorial 6: Customize a Research Environment](tutorials/06_training_tutorial_3.md)
for a short example using direct class methods.

## Read and modify the grid RL formulation

`GridEnv` exposes the problem in the order a researcher reads it:

| RL concept | Class definition |
| --- | --- |
| state | `State`, `build_state` |
| action | `define_action_spaces`, `apply_actions` |
| observation | `observe` |
| network block / physics | `build_network`, `interpret_network_step` |
| physical/economic cost | `costs` |
| constraint signals | `constraints` |
| RL reward | `rewards` |
| transition | `transition` |

`SAGEflexBase` supplies provider ownership, layout, typed device execution,
JIT, validation, horizon handling, and `TimeStep` construction. It deliberately
does not choose rewards, costs, constraints, or a transition. `GridEnv` makes
those choices as ordinary Python/JAX methods.

The built-in hierarchy is:

```text
SAGEflexBase                    execution and validation tools
└── GridEnv                     readable shared grid RL problem
    ├── HEMS                    copper-plate physics
    ├── DistNetEnv              distribution-feeder physics
    └── TransDistNetEnv         coupled transmission/distribution physics
```

The three concrete environments inherit the formulation rather than each
other. Each one has two network responsibilities: `build_network` constructs
and scales the network, while `interpret_network_step` translates one solve
into state, observation, and constraint signals. Transmission-specific
telemetry is the only additional hook. For example, reward shaping stays local
and does not require a new task object:

Researcher-facing formulations and physical blocks stay directly under
`sageflex/envs/`. Host-side construction, batching, validation, and telemetry
assembly live under
`sageflex/envs/tools/`. Put a new equation in the environment or block that
owns its scientific meaning; put repeated execution machinery in `tools/`.

```python
from sageflex.envs.hems import HEMS


class ReturnShapedHEMS(HEMS):
    def rewards(
        self,
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_output,
        next_state,
        costs,
        constraints,
    ):
        rewards = super().rewards(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
            costs,
            constraints,
        )
        return {
            agent: reward + my_shaping_term(next_state, agent)
            for agent, reward in rewards.items()
        }
```

`GridEnv.transition` visibly follows action → devices → agent
aggregation → network → next state → costs/constraints/rewards → termination →
observation. Experiment-only state belongs in `user_state`; a genuinely new
physical state leaf requires a matching `State` and `build_state`. Horizon
truncation, discount, shape checks, and `TimeStep` construction stay in
`SAGEflexBase`.

## Select the environment in a config

Python configs import the exact environment class they use:

```python
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS


config = dict(
    data_path="myenv",
    algorithm=IPPO,
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=42,
    selection_strategy="final",
    validation_seeds=(),
    hours=24,
    dt=0.25,
    data_storage="auto",
    profile_assignments={
        "assignment": {
            "agents": "unique",
            "devices": {"demand": "unique", "solar": "unique"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    num_parallel_envs=8,
    test_fraction=0.25,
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

Top-level `sageflex.build_environment(config, data_split="train" | "test",
episode_provider=provider)` constructs `config.environment` directly.
`network_name` then selects the topology used by that environment. There is no
environment name lookup or fallback.

A project-local environment uses the same path as a built-in. Put the class in
one normal Python file and reference it directly from each experiment config
that uses it:

```text
conf/myenv/
├── env.py
├── ippo.py
└── mappo.py                 # optional; reuses the same env.py
```

Ordinary local imports work at module scope or inside methods, for example
`from local_network import MyNetwork` inside `build_network()`. Each config load
retains its own local modules, so two projects can use the same filenames without
sharing their module objects. Packages and relative imports work too. These
static dependencies are captured with the run even when imported only later.

For portable runs, use ordinary `import` statements rather than dynamically
constructing module names for `importlib.import_module`. See
{doc}`architecture/adr/019-project-local-import-lifetime` for the import boundary.

```python
# conf/myenv/env.py
from sageflex.envs import HEMS


class MyEnvironment(HEMS):
    def rewards(
        self,
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_output,
        next_state,
        costs,
        constraints,
    ):
        rewards = super().rewards(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
            costs,
            constraints,
        )
        return {
            agent: reward + my_shaping_term(next_state, agent)
            for agent, reward in rewards.items()
        }
```

```python
# conf/myenv/ippo.py
from env import MyEnvironment
from sageflex.algorithms.ippo import IPPO


config = dict(
    environment=MyEnvironment,
    algorithm=IPPO,
    # ordinary experiment fields...
)
```

Run the config through the unchanged CLI:

```bash
sageflex train conf/myenv/ippo.py
```

`environment` must be a module-level `SAGEflexBase` subclass. Selection
is explicit: importing the module has no registration side effect, and
SAGEflex does not scan the directory for subclasses. Run artifacts identify
the class by `module:qualname` and bind project-local source by hash; the short
class name is only a display label.

The class used to prepare data is exactly the class later instantiated by the
factory. A subclass inherits its parent's `agent_spec`, `device_specs`, and
`network_profile_requirements(config)`. Declaring a custom `agent_spec` or
`device_specs` on the class automatically changes data authoring and provider
requirements. A genuinely new network family must implement the build-time
method explicitly:

If this config is used as a sweep base, SAGEflex copies its imported
config-local modules into the generated config directory. The generated child
therefore resolves the same `env.py`; the user does not copy or register it a
second time.

```python
class MyEnvironment(GridEnv):
    @classmethod
    def network_profile_requirements(cls, config):
        del cls, config
        return (MY_NETWORK_PROFILE_REQUIREMENT,)
```

This method may only return network-target `ProfileRequirement` values. It
runs before environment construction and must not read episode rows. An
explicit `NetworkBlock` continues to supply its own exact
`profile_requirements` tuple.

The config, environment class, source hash, and imported config-local Python
modules are recorded in the run bundle. Evaluation therefore reconstructs the
same class without a global registry or a separately maintained environment
specification.

## Runtime construction and provider ownership

The `sageflex train` runner and run-directory evaluator both use
`sageflex.build_experiment`. The builder resolves one Grain provider from:

- `config.agent_configs`;
- `config.profile_assignments`;
- episode length, storage, split, batch-size, and seed settings.

It passes that provider directly to the selected environment without mutating
the immutable config. The returned context owns the provider, environment,
resolved metadata, and (for `purpose="training"`) learner:

```python
import sageflex

config = sageflex.load_config("conf/my_experiment.py")
with sageflex.build_experiment(config, purpose="evaluation") as runtime:
    env = runtime.environment
    episode_provider = runtime.episode_provider
```

Context exit closes provider resources. A new network-shell constructor must
accept and forward the explicit provider:

```python
from sageflex.envs import GridEnv


class MyEnv(GridEnv):
    def __init__(self, agent_configs, *, episode_provider, **kwargs):
        super().__init__(
            agent_configs=agent_configs,
            episode_provider=episode_provider,
            **kwargs,
        )
```

Do not construct a second provider inside the environment.

`build_environment` is deliberately strict: it does not create, select, or close a
provider. Direct environment-only use calls
`sageflex.build_environment(config, data_split=..., episode_provider=provider)` and owns that
provider's lifecycle. Prefer the context-managed builder unless a focused
environment test needs direct control.

## Environment protocol

Direct environment loops use one explicit functional protocol:

```python
state, time_step = env.reset(key, episode_step)
next_state, next_time_step = env.step(
    step_key,
    state,
    actions,
    next_episode_step,
)
```

`reset` is fully JIT-compatible. It samples the configured physical initial
state and clips that sample to the construction-time device domain. To start
an eager evaluation from an explicit physical state, use the host validation
boundary instead:

```python
state, time_step = env.reset_from_state(
    key,
    episode_step,
    init_state_arrays,
)
```

`init_state_arrays` is a tuple in `env.physical_state_fields` order. Every
leaf must be exact `float32 (D,)`, finite, and inside the configured bounds for
all `D` devices. Invalid values fail before JAX traces environment arithmetic.
`reset_from_state` is therefore an eager API and must not be called from inside
`jax.jit`; compiled evaluators validate an external state once on the host and
then carry only environment-produced state through the compiled rollout.

`EnvState` is the fixed-shape simulation carry. Treat its concrete fields as
provisional unless a custom class method explicitly needs them. `TimeStep`
is the public algorithm-facing value:

| Field | Shape and dtype | Meaning |
| --- | --- | --- |
| `observations[agent]` | `float32 (O_agent,)` | local policy input |
| `global_observation` | `float32 (S,)` | CTDE input, stored once |
| `rewards[agent]` | `float32 scalar` | reward for the preceding action |
| `first` | `bool scalar` | true only for the reset result |
| `terminated` | `bool scalar` | task-defined terminal condition |
| `truncated` | `bool scalar` | core-owned finite-horizon boundary |
| `discount` | `float32 scalar` | `0` after termination or truncation, otherwise `1` |
| `costs` | `StepCosts` | typed normalized and physical-unit costs |
| `constraints` | `ConstraintValues` | named violations, margins, and applicability masks |

`StepCosts` agent leaves are `float32 (A,)` and global leaves are float32
scalars. `ConstraintValues` uses `float32 (A,)` or `bool (A,)` agent leaves and
scalar global leaves.

Reset returns the initial observation with zero rewards, costs, and constraints,
`first=True`, and `discount=1`. `step` never resets automatically: callers stop
or reset explicitly when either boundary flag is true. The final action uses a
repeated last exogenous row as a sentinel, so algorithms must not bootstrap
beyond a truncated finite-data episode.

This is an intentional pre-1.0 breaking change. The old `(observations, state)`
reset result and five-value `step_env` result have no compatibility aliases.

## Customize behavior with class methods

Override only the scientific method your experiment changes. Call `super()`
when retaining the built-in equation, as in the reward example above. Declare
custom `agent_spec` and `device_specs` as immutable class attributes so
`init-data`, construction, and runtime all read the same schema.

`user_state` may be any JAX-compatible PyTree, but its PyTree definition, leaf
shapes, and leaf dtypes must remain exact across transitions. Observations must
have exactly the configured agent keys, and every value must be a rank-one
`float32` array. The typed-device path maps actions to one flat `float32 (K,)`
component vector, where `K` is the sum of controllable-device action dimensions.

### Centralized information

Override `observe_global(state, observations)` for a centralized learner's input.
It runs on the initialized state at reset and the completed state after each
transition. Return a fixed-width `float32 (S,)` vector; `S` need not equal the
sum of local observation widths. Actors still receive only `observe()` outputs.
For example, a critic can read the full current physical state:

```python
import jax.numpy as jnp
from sageflex.envs import HEMS

class CentralHEMS(HEMS):
    def observe_global(self, state, observations):
        return jnp.concatenate((
            state.soc, state.indoor_temp, state.previous_generator_power,
            state.substation_power[None],
        ))
```

Select `environment=CentralHEMS` and, for MAPPO,
`critic_input_mode="global_state_plus_local"`. The default implementation
concatenates local observations; the alternative `joint_obs_plus_local` mode
continues to use locals regardless of this hook. Do not expose future profiles
as current state unless that information is genuinely available to the policy.

### Task-level global constraints

Declare the additional name at construction, then write its formula in
`constraints()`. Network output need only contain network-owned constraints;
the final environment output must contain all declared task and network names.
This example limits the squared magnitude of the original policy commands:

```python
import jax
import jax.numpy as jnp
from sageflex.envs import HEMS

class CommandBudgetHEMS(HEMS):
    def build_network(self, **kwargs):
        super().build_network(**kwargs)
        self.global_constraint_names = [*self.global_constraint_names, "command_budget"]
        self.global_constraint_raw_names = {
            **self.global_constraint_raw_names, "command_budget": "command_budget_squared",
        }

    def constraints(self, previous_state, actions, device_step, agent_metrics, network_output, next_state):
        constraints = super().constraints(
            previous_state, actions, device_step, agent_metrics, network_output, next_state,
        )
        margin = sum(jnp.sum(command ** 2) for command in actions.values()) - 0.5
        violation = jax.nn.relu(margin)
        return constraints.replace(
            normalised_global_violations={**constraints.normalised_global_violations, "command_budget": violation},
            raw_global_violations={**constraints.raw_global_violations, "command_budget_squared": violation},
            normalised_global_margins={**constraints.normalised_global_margins, "command_budget": margin},
            raw_global_margins={**constraints.raw_global_margins, "command_budget_squared": margin},
            global_applicability={**constraints.global_applicability, "command_budget": jnp.asarray(True)},
        )
```

Save the class at module scope, import it in your normal experiment config,
and select `environment=CommandBudgetHEMS`. For fixed-penalty algorithms, add
`"command_budget": 2.0` to `constraint_penalties`; choose the weight for your
research objective. Here raw and normalized magnitudes are identical because
the budget is dimensionless. No `interpret_network_step()` override is needed.

### Agent/device mapping toolkit

Every built-in shell exposes one immutable `env.mapping`. It derives all
reverse indices from the configured agent names, the device-to-agent ownership
vector, and the controllable-device rows. No dense `(A, D)` ownership matrix or
padding is created.

| Field | Shape | Meaning |
| --- | --- | --- |
| `device_to_agent` | `int32 (D,)` | physical device row to logical agent row |
| `controllable_device_indices` | `int32 (C,)` | controllable row to physical device row |
| `device_to_controllable_position` | `int32 (D,)` | physical row to controllable row; passive rows are `-1` |
| `controllable_to_agent` | `int32 (C,)` | controllable row to logical agent row |
| `agent_device_indices` | ragged tuple of `int32` arrays | physical rows owned by each agent |
| `agent_controllable_device_indices` | ragged tuple of `int32` arrays | controllable physical rows owned by each agent |
| `agent_controllable_positions` | ragged tuple of `int32` arrays | controllable rows owned by each agent |

The mapping methods preserve trailing feature axes and use explicit float32
array contracts:

```python
def map_actions(env, actions):
    # Each action leaf is float32 (1,); repeat it over owned action components.
    return env.broadcast_agent_commands(actions)


def aggregate_metric(env, device_metric):
    # device_metric: float32 (D, F) -> agent_metric: float32 (A, F).
    return env.mapping.sum_device_values_to_agents(device_metric)
```

`stack_agent_dict` converts equal-shaped agent leaves to `(A, *F)` in the
configured agent order, and `agent_array_to_dict` performs the inverse split.
`agent_values_to_devices` gathers `(A, *F)` values into all or an explicit
static subset of device rows. `sum_device_values_to_agents` performs one
scatter-sum. Action layout is separate: `GridEnv.apply_actions` returns the
flat physical component vector, and `GridEnv.broadcast_agent_commands` repeats
one scalar continuous command over all components owned by each agent. These
operations expand into ordinary JAX array operations when the environment is
traced; they add no per-step Python dispatch.

`GridEnv.costs`, `constraints`, and `rewards` return the three public signal
groups directly. The transition writes them to `TimeStep.costs`,
`TimeStep.constraints`, and `TimeStep.rewards`.

Override `transition` only when the model order cannot use the standard
pipeline. It receives `(key, state, actions, next_episode_step)` and must return
a complete `CoreTransition`. Its `EnvState` PyTree, leaf shapes, and leaf dtypes
must remain fixed. A full transition owns device/network execution, state
construction, costs, constraints, rewards, task termination, observations, and
the opaque `telemetry_context`. The base still owns time
progression, horizon truncation, discount, and construction of the public
`TimeStep`; a custom method cannot bypass that boundary.

There is intentionally no plugin registry, behavior DSL, optional callback, or
runtime fallback in this path.

The run bundle records the environment class, device catalogue, and network
source. Module-level definitions alongside the experiment config may remain in
the ignored `projects/` directory: their source is copied into the run's
`local_source/` and reconstructed during evaluation. Source in the installed
package or recorded checkout is identified separately. Closures, lambdas, and
other callables without reconstructable source are not supported.

## Learner and telemetry boundary

The bundled IPPO and primal-dual learners deliberately expose a narrower
compiled-policy boundary than the environment authoring surface:

- every agent observation is a rank-one `float32` vector;
- every agent action is a flat vector; dimensions may differ between agents;
- agents with matching observation/action dimensions and network structure
  execute together without padding. Parameter sharing is a separate explicit
  configuration choice, not a consequence of batching;
- standard continuous vectors are `float32 Box[-1, 1]`, while standard
  discrete vectors are `int32 MultiDiscrete` bin indices;
- controllable-device `action_type` and `discrete_action_bins` values must match the
  environment-wide values;
- rollouts are synchronous and scan a fixed configured horizon.

Custom environment loops may use a broader policy interface, but the bundled
learners reject incompatible shapes rather than silently padding or adapting
them.

Training calls `step`, which returns only `(next_state, time_step)`. Evaluation
and visualization may call `step_with_telemetry`, which performs the same
transition once and returns `(next_state, time_step, telemetry)`. Telemetry is
strictly opt-in: it is not materialized in the training path or stored in
`TimeStep`. Its keys, units, dtypes, and shapes must match `telemetry_schema`
exactly.

### Inspect custom logic with a short rollout

Use the standard rollout collector in eager mode instead of rewriting
reset/step loops inside an experiment or notebook:

```python
import jax
import jax.numpy as jnp
import sageflex

from sageflex.viz.rollouts import collect_rollout


config = sageflex.load_config("conf/my_experiment.py")
with sageflex.build_experiment(config, purpose="evaluation") as runtime:
    env = runtime.environment

    def constant_actions(_time_step, _state, key):
        actions = {
            agent: jnp.full(
                env.action_space(agent).shape,
                0.25,
                dtype=jnp.float32,
            )
            for agent in env.agents
        }
        return actions, key

    rollout = collect_rollout(
        env,
        constant_actions,
        jax.random.PRNGKey(0),
        episode_index=0,
        num_steps=4,
        jit=False,
    )

# A leading T_scenario dimension is added to every rollout history.
rollout.actions
rollout.states.user_state
rollout.time_steps.observations
rollout.time_steps.rewards
rollout.time_steps.costs
rollout.time_steps.constraints
rollout.time_steps.terminated
rollout.time_steps.truncated
rollout.time_steps.discount
rollout.telemetry
```

`jit=False` deliberately runs this short custom-state and accounting experiment
eagerly. Omit it for a compiled full-episode visualization. Invalid step counts
and episode indices raise immediately instead of being clamped or wrapped. The
collector stops when a task terminates or the horizon truncates; it never
auto-resets. At the normal episode boundary, the final transition explicitly
reuses the last available exogenous sample, matching the learner's fixed-horizon
protocol.

## Dimensions and batch contract

Keep these dimensions distinct:

- `A`: logical agents and meter tariffs;
- `D`: all physical devices, including passive demand and solar;
- `C`: controllable catalog entries (battery, heat pump, and generator in the
  built-in catalog).

Every compact Grain leaf is `float32 (B, P_group, T)`:

```text
episode_batch["agent"]["import_price"]
episode_batch["agent"]["export_price"]
episode_batch["demand"]["demand"]
episode_batch["solar"]["solar"]
episode_batch["heat_pump"]["outdoor_temp"]  # when used
```

Agent and device layouts map configured targets to compact source rows. These
layouts are static provider metadata, not batch leaves. With `shared`,
`P_group` remains one even when several targets use the profile.

Environment state contains current values only, in an immutable schema-named
tree:

```text
profile_values["agent"]["import_price"]:       float32 (A,)
profile_values["agent"]["export_price"]:       float32 (A,)
profile_values["demand"]["demand"]:             float32 (N_demand,)
profile_values["solar"]["solar"]:               float32 (N_solar,)
profile_values["heat_pump"]["outdoor_temp"]:    float32 (N_heat_pump,)
policy-observation rows:                          sized by C
device-command components before block decode:   sized by K = sum(action_dim)
```

Full `(P_group, T)` histories remain outside state and `jax.lax.scan`. The
provider's static `source_rows` and `scales` gather each current compact slice
directly into its exact `(N_target,)` leaf; there is no transient `(D,)`
profile padding.

If a custom environment requires another time series, extend the exact schema,
compact batch, and explicit block profile use together. Do not read an optional
column or provide a runtime default.

A `GridEnv` subclass declares `agent_spec` and `device_specs` as immutable
class attributes. The built-in grid aggregation requires the canonical `import_price`
and `export_price` signals. A custom environment may add exact signals such as
carbon intensity and consume them directly in `observe`, `costs`, or `rewards`.
Removing either tariff is not a supported fallback path.

## Physical accounting contract

The built-in device contribution convention is:

```text
demand       +demand
solar        -solar
battery      actual battery power
heat_pump    actual heat-pump power
gen          -actual generation
```

All owned-device contributions are summed to `float32 (A,)` meter load.
Import/export prices are agent-level signals and are applied once after this
aggregation. Local degradation, comfort, and generator costs are then added.

Passive devices have no actions and do not add policy-observation rows. The
standard net-demand observation aggregates the device signals declared by
`ProfileTelemetry.net_demand_sign`: `+1` for consumption, `-1` for generation,
and `0` to exclude a signal. Built-in demand and solar already declare these
signs. A custom type can opt in by naming its profile signal, whose values after
target scaling must be in kW. The provider uses the same signal/sign metadata
for train-only normalization and cached numerical bounds.

Without this declaration, a custom passive type still contributes to meter
accounting and the network through its device-step result, but not to this
observation feature. Override `observe` for other custom power/state features.

## Add a device type

Device execution is explicit rather than discovered through imports. The
default catalog in `sageflex.envs.device_catalog` defines the built-in types
and their order within each execution phase:

```python
from sageflex.envs.device_catalog import DEVICE_SPECS


tuple(
    spec.type_name
    for spec in DEVICE_SPECS
)
# ("demand", "solar", "battery", "heat_pump", "gen")
```

At construction, the environment:

1. validates every configured type against this catalog;
2. builds each block through its `from_config(...)` class method;
3. groups blocks by device type, exact JAX PyTree definition, and dynamic-leaf
   shape/dtype signature;
4. creates immutable, exact-size `DeviceBatchPlan` objects;
5. runs all passive plans, then all controllable plans, then the network.

The Python plan loop is expanded while `step` is traced because the
environment is a static JIT argument. It is not a per-step Python loop. There
is no heterogeneous padded tensor, runtime type switch, or implicit subclass
registry. Devices of the same type with different genuinely static execution
options, such as `device_safe_clipping` or `use_nonlinear_efficiency`, become
separate exact-size plans. Numeric physical parameters remain batched JAX
leaves. A passive type
listed later in the catalog still runs in the passive phase; catalog order is
preserved within the passive and controllable phases separately.

A new static passive block implements four small hooks:

```python
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from sageflex.envs import DeviceNumericBounds


@dataclass(frozen=True, slots=True)
class BlockFixedLoad:
    power_kW: float

    @classmethod
    def from_config(
        cls,
        config,
        *,
        dt,
        episode_length,
        capacity_scale,
        default_action_type,
    ):
        del dt, episode_length, capacity_scale, default_action_type
        return cls(power_kW=float(config["power_kW"]))

    def metadata_values(self):
        # max power, capacity, setpoint, deadband
        return self.power_kW, 0.0, 0.0, 1.0

    def numeric_bounds(self):
        # Exact float32 construction bounds for one device and one step.
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(abs(self.power_kW)),
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def step_batch(blocks, global_state, device_indices, profile_values):
        del global_state, profile_values
        return jnp.asarray(
            [block.power_kW for block in blocks],
            dtype=jnp.float32,
        )
```

Add it to one explicit environment subclass:

```python
from sageflex.envs import DeviceSpec
from sageflex.envs.device_catalog import DEVICE_SPECS
from sageflex.envs.hems import HEMS


FIXED_LOAD_SPEC = DeviceSpec(
    type_name="fixed_load",
    block_class=BlockFixedLoad,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=5,
    q_over_p=0.2,
)


class FixedLoadHEMS(HEMS):
    device_specs = (*DEVICE_SPECS, FIXED_LOAD_SPEC)
```

Construct `FixedLoadHEMS` with an `agent_configs` entry whose
`type="fixed_load"`. No registry or callback bundle is needed for direct Python
use. A reusable CLI/config integration may bind the class explicitly at build
time.

`q_over_p` is the fixed reactive-to-active power ratio used by the
network block. The built-in HEMS task does not place a constraint on the
reported copper-plate reactive total.

Every selected `type_name` and `type_code` must be unique. Passive specs cannot
declare a state field or constraints, and their `step_batch` must return exactly
one float32 power contribution per block with shape `(N_batch,)`.
`net_load_abs_kW` must conservatively bound the absolute meter contribution for
every valid one-step input. `local_cost_abs` must likewise bound the absolute
one-step `raw_cost` after `dt`, in the same monetary unit as agent tariff
accounting. A controllable block also returns one `ConstraintNumericBounds` per
declared `ConstraintSpec`, in the same order and with the same name. Its raw and
normalised maxima bound `relu(margin)` for every valid state, action, and profile
value. All bound scalars must be finite non-negative `np.float32` values.
Understating any bound invalidates the numerical construction contract; the
environment uses them to reject owner and network reductions that could
overflow before JAX tracing.

A controllable block additionally implements:

- `get_action_space()` returning its fixed action vector: a float32 `Box` with
  shape `(action_dim,)`, a scalar `Discrete` when `action_dim == 1`, or a
  `MultiDiscrete` vector for several categorical controls;
- `initial_state_bounds()` returning scalar float32
  `(initial, lower, upper, perturb_scale)`;
- `observe(state, device_idx, remaining_episode_fraction, profile_values)` returning
  scalar float32 `(resource, urgency)`;
- `step(state, raw_action, device_idx, profile_values)` receiving this device's
  own `(action_dim,)` vector and returning scalar float32
  next-state, net-load, actual-power, and raw-cost fields plus every signed
  margin named by its `ConstraintSpec` values.

Ordinary action-based stepping requires `step`, not a separate decoder.
The requested-power interface additionally calls `decode_action` and
`step_from_requested_power`; implement both if the device supports that
interface. `decode_actions_to_requested_power` uses the decoder to return
physical kW for derivative checks. The environment validates the vmapped
step leaves as float32 `(N_batch,)` before scattering them into global buffers.

Continuous IPPO/MAPPO send **raw Gaussian commands**, which may exceed the
nominal `[-1, 1]` Box. A custom device must bound its execution input locally,
for example `command = jnp.clip(raw_action, -1.0, 1.0)` before converting it to
power. Do not replace the original policy actions seen by `costs`, `constraints`,
`rewards`, or user-state hooks. This nameplate decoding applies regardless of
`device_safe_clipping`; that separate option adjusts feasible device state
transitions (such as SOC or ramp limits) and does not enforce network limits.

For each exact device batch, the coordinator passes actions with shape
`(N_batch, action_dim)`. `jax.vmap` gives each block one `(action_dim,)` row.
For example, two compatible inverters with active- and reactive-power controls
run together as `(2, 2)`; a scalar battery remains in its own compatible plan.
No action array is padded to the number of physical devices.

`profile_values` is an immutable mapping from the
signals declared by that batch's `ProfileSchema` to `float32 (N_batch,)`
values. Profile-free blocks receive an empty mapping. Under `jax.vmap`, a
controllable block sees one scalar from each profile signal; a passive `step_batch`
receives the full exact batch vector.

The controllable block must be a registered JAX PyTree, normally a
`flax.struct.dataclass`. All dynamic leaves in one exact batch have the same
shape and dtype. A different leaf shape or dtype creates another exact-size
plan rather than padding either variant. Plain Python dataclasses are suitable
for passive blocks, whose `step_batch` receives the tuple directly, but not for
vmapped controllable blocks.

Its `DeviceSpec` sets `controllable=True`, names the existing global-state
array updated by the block, and lists any `ConstraintSpec` mappings. The block
may return its own Flax result dataclass; the coordinator only requires the
common power, cost, next-state fields and the result fields named by its
constraint specs.

Set `ConstraintSpec.terminal=True` only for a violation evaluated at the final
transition of each episode. Stateful evaluation reports terminal constraints
for configured device types; ordinary per-step constraints keep the default
`terminal=False`.

Set a custom controllable device's config `action_dim` to its positive fixed
width, and make `get_action_space()` report the same width. The standard agent
action concatenates owned device vectors in config order. `define_action_spaces`
and `apply_actions` may expose a different flat policy interface, but
`apply_actions` must map it to `float32 (K,)`, where `K` is the total number of
device-command components. Built-in blocks use `decode_action()` to map their
commands to requested physical setpoints. The battery, generator, and heat pump
remain scalar because their present equations each define one control.

The standard transition always keeps float32 `(D,)` arrays named `soc`,
`indoor_temp`, and `previous_generator_power`, even when the selected catalog omits one of
their built-in device types. A new block that reuses one of those state
semantics needs only the block, its `DeviceSpec`, and the replaced
`device_specs` tuple. Additional experiment state belongs in `user_state`. A
genuinely new first-class physical state field requires a new State/environment
shell and transition model; it is never inferred at runtime.

Device configs describe physics and local operating costs; they do not contain
reward or penalty coefficients. Reward shaping belongs in
`rewards`, which receives both costs and constraint values without coupling
task choices to device equations. Legacy device-level penalty keys are rejected
as unknown config fields.

Similarly, a static block needs no dataset change. A new profile-backed type
**must** add one immutable `ProfileSchema` to its `DeviceSpec`; this schema is
the source of truth read by `sageflex init-data --config ...` and
`sageflex verify-data --config ...`. It defines the generated CSV signals,
units, bounds, and optional static scale. The dataset must declare the matching
manifest group and columns, `profile_assignments.assignment["devices"]` must contain
the same group key, and the source IDs must satisfy the selected assignment
mode. The resolved plan can
then contain its static source rows and scales. Its block reads the named values
passed explicitly to `step_batch`, `step`, or `observe`. No new `EnvState` field
or central current-step switch is required. The loader will not guess a column,
alias, unit, conversion, or missing signal.

If a new device consumes external time series but its `DeviceSpec` omits
`profile_schema`, `init-data` deliberately does not create a template for it
and the runtime cannot inject those values. Do not add its columns to the CLI
or loader directly; declare the scientific data boundary beside the device.
The config selected by `init-data --config ...` resolves the same class-level
`device_specs` tuple as environment construction, so the CLI does not maintain
a second custom-device catalog.

Bounds are optional per signal, not inferred from the unit. For example, a
normalized load profile can state its semantics directly. The schema
`group` must exactly equal its owning `DeviceSpec.type_name`; this keeps the
manifest, resolved plan, and typed device batch on one canonical key.

```python
from sageflex.data import ProfileSchema, ProfileSignal
from sageflex.envs import DeviceSpec


PROFILED_LOAD_SCHEMA = ProfileSchema(
    group="profiled_load",
    signals=(
        ProfileSignal(
            "demand",
            "unitless",
            minimum=0.0,
            maximum=1.0,
        ),
    ),
    # The loader multiplies the normalized profile by this device config field.
    scale_parameter="peak_power_kW",
)

PROFILED_LOAD_SPEC = DeviceSpec(
    type_name="profiled_load",
    block_class=BlockProfiledLoad,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=6,
    q_over_p=0.2,
    profile_schema=PROFILED_LOAD_SCHEMA,
)
```

`BlockProfiledLoad.step_batch(...)` then reads
`profile_values["demand"]`. Those values already have shape `(N_batch,)` and
already include each configured device's `peak_power_kW`; the block must not
read the CSV or multiply the scale a second time.

A signed or otherwise unbounded `unitless` custom signal omits those bounds;
it is still checked for numeric finite values.

## Required invariants

Construction or stepping should fail if:

- provider agent/device counts differ from the flattened config;
- provider `episode_length` differs from `round(hours / dt)`;
- a batch leaf is not exactly `float32 (B, P_group, T)`;
- a data-backed `DeviceSpec.profile_schema.group` differs from its `type_name`;
- a layout length or source index is invalid;
- any current profile leaf is not `float32 (N_target,)` for its resolved group;
- a device batch's `profile_target_rows` does not exactly map its configured
  devices into that group;
- an agent has no controllable device;
- passive devices define action fields;
- a controllable block is not a registered JAX PyTree or has a non-array leaf;
- custom user state changes PyTree structure, leaf shape, or dtype;
- observations are not same-key rank-one `float32` arrays;
- mapped device commands are not exactly `float32 (K,)`;
- `DeviceNumericBounds` is missing, malformed, or understates any net-load,
  local-cost, or named raw/normalised violation maximum;
- a device-to-owner or network-wide bound plus its float32 reduction guard is
  not finite;
- accounting or telemetry keys, shapes, or dtypes differ from their schemas;
- the batch pytree or scan-carry shapes change across steps.

Do not tile shared profiles, pad irrelevant histories, truncate timelines, or
put mappings into the batch.

## Tests

A focused custom-environment suite should cover:

1. factory construction with the selected environment class;
2. provider count and episode-length mismatches;
3. exact compact batch groups, shapes, and dtypes;
4. `shared` retaining one profile for several targets;
5. passive blocks contributing power but no action/observation rows;
6. agent-level net metering and tariff application;
7. a jitted, vmapped reset and complete `lax.scan`;
8. state fields containing no episode histories;
9. catalog plan order, exact device indices, and control positions;
10. devices with different static PyTree metadata forming separate plans;
11. every block receiving the environment's actual `episode_length`;
12. custom user-state PyTree stability under `jit`, `vmap`, and a complete
    `lax.scan`;
13. custom observation, reward, termination, and action mappings at their exact
    learner-facing shapes;
14. task termination, horizon truncation, discount, and the no-auto-reset
    boundary;
15. `step_with_telemetry` matching its schema without adding telemetry to the
    training `TimeStep`;
16. exact `DeviceNumericBounds` and ordered `ConstraintNumericBounds` failures
    for wrong type, shape, dtype, name, count, sign, and finiteness;
17. startup rejection when device, owner, cost, constraint, reactive-power, or
    network-wide aggregation can exceed a finite float32 bound;
18. network-declared successful substation P/Q bounds covering any loss or
    transformation before task constraint normalization.

Run:

```bash
uv run pytest tests/unit/envs -q
sageflex train conf/myenv/ippo.py
```

See the strict [Dataset Authoring Guide](tutorials/06_dataset_authoring.md).
