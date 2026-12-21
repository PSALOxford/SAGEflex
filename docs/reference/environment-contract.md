# Environment methods

The reset/step protocol is **public**. Concrete state fields and telemetry
dictionaries are **provisional**.

`GridEnv` is the only environment base. HEMS, DistNetEnv and TransDistNetEnv
inherit it directly. Construction, batching and validation use plain tools.

## Reset and step

```python
state, time_step = env.reset(reset_key, episode_step)
next_state, next_time_step = env.step(
    step_key,
    state,
    actions,
    next_episode_step,
)
```

Both functions are pure with respect to their inputs and compose with
`jax.jit`; randomness arrives only through explicit PRNG keys. `episode_step`
is a fixed-schema tree of current profile values. The core step never
auto-resets.

The transition order is:

1. decode exact per-agent action vectors;
2. step exact-size homogeneous device batches;
3. aggregate device contributions at each agent meter;
4. solve the selected network;
5. derive the next physical and user state;
6. compute costs, constraints, reward, and accounting;
7. compute termination from that accounting;
8. observe the completed next state;
9. advance the core clock and construct one `TimeStep` with horizon truncation
   and discount in the outer environment step.

## Minimal reset and step

Use the same three-site example as the [CPU quickstart](../quickstart.md).
Provider access is provisional. The environment reset and step signatures
are public.

```python
import jax
import jax.numpy as jnp
import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, IPPO, training_updates=2, num_parallel_envs=4)
with sageflex.build_experiment(config, purpose="training") as runtime:
    env = runtime.environment
    profiles = runtime.episode_provider.get_episode_profiles(0, split="train")
    first_row = jax.tree.map(lambda series: jnp.asarray(series[:, 0]), profiles)
    next_row = jax.tree.map(lambda series: jnp.asarray(series[:, 1]), profiles)
    reset_key, step_key = jax.random.split(jax.random.key(0))
    state, first = env.reset(reset_key, first_row)
    actions = {
        agent: jnp.zeros(spec.shape, dtype=spec.dtype)
        for agent, spec in env.action_spec().items()
    }
    next_state, time_step = env.step(step_key, state, actions, next_row)
    print({agent: obs.shape for agent, obs in time_step.observations.items()})
```

This performs one physical transition, not a learning update. Physics uses
the first profile row; the returned observation uses the next row. Stop at
either ending flag rather than continuing into another episode automatically.

## State

State is a fixed-structure JAX PyTree. Algorithms should pass it between steps
without depending on environment-specific fields.
The common dynamic leaves use `int32` for completed-step index `t` and
`float32` for physical arrays. Profile leaves are exact-size `float32` vectors.
Network-specific state may extend the tree without changing the protocol.

The built-in physical state fields are:

| Field | Unit | Meaning |
| --- | --- | --- |
| `stored_energy_kWh` | kWh | Battery energy, not fractional SOC |
| `indoor_temperature_degC` | °C | Indoor temperature |
| `previous_generator_power_kW` | kW | Previous output; positive means generation |
| `slack_p_kW` | kW | Network exchange; positive means import |

The first three fields use device order and shape `(D,)`. Slack power is
a scalar. `build_state` receives these names at both reset and step. Custom
derived fields must be computed there. The provisional `max_line_loading`
field retains its existing environment-specific units: amperes for grid
environments, absolute PCC power in kW for HEMS. Use named telemetry
fields when comparing different environments.

Rollout telemetry records `slack_power_kW` and `slack_reactive_power_kVAr`.
In HEMS the slack supplies the shared PCC. Use `pcc` for its normalised
constraint and `pcc_kW` for its raw margin and violation. See the
[field migration table](compatibility.md) for earlier names. Replay older
checkpoints with their recorded source version.

`reset_from_state` accepts physical initial arrays in `physical_state_fields`
order and converts them to `float32`. Supply `(D,)` arrays with the documented
units. Researchers are responsible for their values and physical validity.
The runtime does not pre-check shapes, state ranges, observations, or telemetry.
Use `validate_env` explicitly when you want an interface check.

## TimeStep

| Field | Shape/dtype | Meaning |
| --- | --- | --- |
| `observations[agent]` | `float32 (O_agent,)` | Decentralized local input; lengths may differ |
| `global_observation` | `float32 (S,)` | One CTDE input, stored once |
| `rewards[agent]` | float32 scalar | Optimization signal |
| `costs.normalised_agent` | `float32 (A,)` | Training-scale operating cost |
| `costs.raw_agent` | `float32 (A,)` | Physical/economic cost |
| constraint agent leaves | `float32 (A,)` | Named violations or signed margins |
| constraint global leaves | float32 scalar | Network/global constraints |
| applicability leaves | matching bool | Whether the physical result makes the constraint meaningful |
| `first`, `terminated`, `truncated` | bool scalar | Boundary flags |
| `discount` | float32 scalar | `0` after termination or truncation, else `1` |

`get_global_state(state, observations)` supplies the centralized input at reset
and after each transition. Its fixed width `S` is independent of the local
observation widths. The default concatenates locals in agent order; a custom
implementation may expose current critic-only state without changing actor
inputs. See [the authoring examples](../custom-environment.md#centralized-information).

Device ownership does not by itself make a constraint applicable at every
step. A `ConstraintSpec(terminal=True)` contributes a checking opportunity
only on the final horizon transition; a step constraint contributes at each
active step. For example, three battery agents over two episodes have six
`soc_end` opportunities, regardless of episode length. Multiple devices owned
by one agent are aggregated at the agent boundary. This changes event-frequency
denominators, not the accumulated violation or reward-penalty equations.

A reset timestep has `first=True`, zero reward/cost/constraint values, and
`discount=1`. Termination is task-defined; truncation is a finite horizon or
data boundary. They are not aliases.

Signed margins are positive when violated and non-positive when feasible.
Violations are non-negative. Solver failure is not a learning constraint: it
remains visible through `SolverStatus`, termination, telemetry, and evaluation
KPIs, while affected voltage or line constraints become inapplicable.

The concrete environment's `constraints()` computes network and task terms.
The shared GridEnv method supplies device terms. The final output
must match the complete declared names, scalar shapes, dtypes, and masks.
An action-budget constraint does not need a placeholder network measurement.

`step_env` calls `device_step` and `network_step` in sequence.
`device_step` returns `DeviceOutput`: physical-state updates and device accounting.
`network_step` returns the state with network fields updated, a
`power_flow_output` of type `PowerFlowOutput`, and device
voltages for `get_obs`. It does not call a separate interpretation hook.
Scientific signal methods receive that physical `PowerFlowOutput` directly.

(numerical-training-interface)=
## Numerical training interface

Learners call `reset_env(key, episode_step)` and
`step_arrays(key, state, actions, next_episode_step)`. Reset returns
`(state, ArrayTimeStep)`; step returns `(state, ArrayTimeStep, converged)`.
They run the same equations as public `reset` and `step`, without constructing
one dictionary leaf per agent.

| Numerical field | Shape | Order |
| --- | --- | --- |
| `actions` | `(sum(U_agent),)` | Agent order, then local action component |
| `observations` | `float32 (sum(O_agent),)` | Agent order, then local feature |
| `rewards` | `float32 (A,)` | Agent order |

Continuous actions are float32; discrete actions are int32. All other timestep
fields have the same types and meaning as `TimeStep`. `converged` is the
Boolean scalar from the current network solve. `vmap` adds a leading
environment axis. Neither entry point auto-resets.

`step_arrays_with_telemetry(key, state, actions, next_episode_step)` returns
`(state, ArrayTimeStep, telemetry)`. It uses the same flat actions and the same
physical solve as `step_arrays`; it does not run a second device or network
step. Evaluation uses this entry point. Public `step_with_telemetry` only
formats observations and rewards as agent dictionaries.

Device construction retains every configured passive and controllable device.
Demand and solar keep their own IDs, owner rows, profile mappings, scales and
per-device outputs. Host-side bounds and metadata are batched; no passive
device is silently replaced by an aggregate meter profile. Discrete category
counts are host metadata, converted by JAX when sampling or checking actions.

Each learner resolves component indices once, then gathers observations into
`(A_group, B, O_group)` and scatters actions back into flat agent order.
Groups have exact observation and action widths: there is no padding.
Parameter-sharing labels remain separate from execution groups.

Scientific hooks use this numerical interface too: `get_obs` returns the flat
observation vector, `get_global_state` receives it, and `rewards` returns `(A,)`.
`apply_actions`, `costs`, `constraints`, and `update_user_state` receive flat
policy commands before device clipping. Override `observation_spec()` whenever
custom `get_obs` changes an agent's width. There is no old-hook compatibility
path. Public `reset`, `step`, telemetry calls, and policy inference retain
agent dictionaries.

`state_spec()` and `time_step_spec()` trace reset with `jax.eval_shape`; they
do not execute its numerical operations. Custom `build_state` and `get_obs`
must therefore support shape tracing as well as ordinary JAX execution.
`observation_spec()` supplies the per-agent observation widths.

## Actions

`env.action_spec()` is authoritative. Standard continuous leaves are flat
`float32 (U_agent,)` arrays with nominal Box bounds `[-1, 1]`. Continuous
IPPO/MAPPO use an unsquashed Gaussian: sampled commands and deterministic policy
means can exceed those bounds. Deterministic evaluation passes the mean unchanged.
Devices clip/decode execution commands to their nameplate limits; scientific
hooks still receive the original policy commands. Standard discrete leaves are flat
`int32 (U_agent,)` categorical indices in `[0, discrete_action_bins)`. Components are
concatenated in configured device order. Device execution uses exact
`(N_group, action_dim)` batches; built-in controllable devices currently have
`action_dim=1`, while the public layout supports fixed multidimensional device
actions.

`env.action_space(agent).contains(action)` checks **nominal space membership**,
not physical feasibility or device clipping. It returns a scalar JAX boolean
and supports `jit`; use `vmap` to check a batch of actions independently.
Use `Box` for continuous commands and `Discrete`/`MultiDiscrete` for integer
categories. Space sampling requires finite bounds; membership alone does not
establish that a physical action is feasible.

`env.step()` accepts those policy-facing actions. Direct physical-coordinate
experiments can use this explicit boundary:
`decode_actions_to_requested_power()` returns float32 `(K,)` requested device
power in kW, and `step_from_requested_power()` advances the transition from
that vector. `step_from_requested_power_with_solver_status()` returns the same
state and `TimeStep` plus the Boolean convergence result from that network
solve, without inferring it from a constraint name. A discrete action ID is
not itself differentiable.

Scientific hooks keep the policy-command meaning of `actions`, in flat array
form. GradMA/GradMAP use `step_arrays()`, which differentiates the complete
action decoding and custom-hook composition. `step_with_solver_status()` is
the equivalent public dictionary entry point.

For a direct kW experiment, pass `policy_actions=actions` to the physical-power
entry if your hooks use commands. Without it those hooks receive an empty
float32 vector, as needed by the built-in action-independent signals; kW is never
silently relabelled as normalized actions. There is no unique inverse after
clipping or discrete decoding. A derivative with respect to kW while holding
`policy_actions` fixed is only a **partial derivative**; differentiate the
ordinary action entry for the complete action-dependent objective.

## Observation features

Each built-in controllable device contributes eight float32 features in this
order: normalized time, normalized resource, owner passive net demand, import
price, export price, outdoor temperature, terminal urgency, and local voltage.
An agent observation concatenates the rows for its controllable devices.
No presence mask or universal padding is added.

For episode length $L$, completed-step index $t$, and
$t_s=\min(t,L-1)$, the common features are

$$
\tau=\frac{t_s}{L},\qquad
\widehat x=\frac{x-x_{\min}^{train}}
{x_{\max}^{train}-x_{\min}^{train}+10^{-5}},\qquad
\widehat v=\frac{v-1}{\max((v_{max}-v_{min})/2,10^{-6})}.
$$

The min--max expression is used independently for owner passive net demand,
import price, export price, and heat-pump outdoor temperature. Its extrema are
fitted on the training split only. Non-heat-pump rows receive outdoor feature
zero. The device resource and urgency terms are:

| Device | normalized resource | terminal urgency |
| --- | --- | --- |
| battery | $E/C$ | $(E_{target}-E)/(rC/2)$ |
| heat pump | $(T-T_{set})/\delta$ | $(T_{target}-T)/(r\delta)$ |
| generator | $P_{previous}/P_{max}$ | $0$ |

Here $r=\max(1,L-t_s)/L$ is the remaining-horizon fraction and $\delta$ is
the heat-pump comfort deadband. Observations returned by `step` use the
completed next state and the network voltage observation from that transition.

## Callable reference

These descriptions come from the methods used by the built-in environments.
Tutorials 2 and 3 contain complete reset/step loops.

```{eval-rst}
.. automethod:: sageflex.envs.GridEnv.__init__

.. automethod:: sageflex.envs.GridEnv.reset

.. automethod:: sageflex.envs.GridEnv.step

.. automethod:: sageflex.envs.GridEnv.reset_env

.. automethod:: sageflex.envs.GridEnv.step_arrays

.. automethod:: sageflex.envs.GridEnv.step_with_telemetry

.. automethod:: sageflex.envs.GridEnv.get_obs

.. automethod:: sageflex.envs.GridEnv.get_global_state

.. automethod:: sageflex.envs.GridEnv.action_spec

.. automethod:: sageflex.envs.GridEnv.observation_spec

.. automethod:: sageflex.envs.GridEnv.state_spec

.. automethod:: sageflex.envs.GridEnv.time_step_spec
```
