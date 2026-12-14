# Software architecture

An experiment starts with a Python configuration and a set of verified
profiles. The environment maps a policy’s actions to devices, solves the
network and returns the observations, costs and constraint violations
for the next decision.

:::{figure} /_static/paper/modules.svg
:width: 100%
:class: sf-paper
:alt: SAGEflex modules and their dependencies, from devices and networks to training, evaluation and visualisation.

The environment connects the physical model to the learner. You can also
call the network solver directly, without building an environment.
:::

The `devices` and `networks` modules define the physical equations.
`agents` assigns devices to controllers. `data` supplies the profiles.
`env_tools` resolves the layout before `envs` runs a transition.

Each learner in `algorithms` owns its update rule. `algorithm_tools`
provides common training operations. `evaluation` replays a saved policy,
and `viz_tools` plots the resulting traces. File access and name resolution
stay outside the compiled step.

## Experiment vocabulary

Environment
: The multi-agent control problem. It defines state, actions, observations,
  costs, constraint signals, rewards, termination, and transition ordering.

Agent
: One logical controller and billing meter, such as a home. An agent may own
  several physical devices. Its action is a flat vector containing the action
  components of its controllable devices in config order.

Physical device
: A model that contributes power, local cost, state updates, and possibly
  constraint signals. Device instances are exact-size JAX PyTrees.

Controllable device
: A device that uses policy action components. Batteries, heat pumps, and
  generators are the maintained built-ins. Their current built-in action
  dimension is one. Custom devices can use any fixed positive `action_dim`.

Passive device
: A profile-driven physical contribution with no action or observation row.
  Built-in demand contributes positive load; built-in solar contributes
  negative load.

Network
: A pure `NetworkBlock` selected at build time. It maps meter P/Q injections
  and network-owned profiles to substation exchange, solver status, typed
  measurements, and fixed-shape network state.

Profile data
: Verified chronological time series for agent tariffs, profile-backed
  devices, and network-owned fixed demand. Assignment maps each target to one
  source ID once for the complete run. The assignment does not change between
  episodes.

Scenario
: The resolved episode identity and its chronological profile slice. Scenario
  order is controlled by the experiment code. The low-level scenario and provider
  objects are provisional interfaces. Configure the data splits and use
  `reset`/`step` instead of depending on provider internals.

State
: The dynamic fixed-shape PyTree passed between transitions. Concrete state
  fields are provisional. Algorithms that support different environments must
  not depend on environment-specific state fields.

TimeStep
: The public result of reset or step: per-agent observations and rewards, one
  global observation, typed costs and constraints, and scalar boundary flags.

## Build time and runtime

At build time SAGEflex:

1. loads and validates a Python config;
2. validates the data certificate, schema, resolution, and assignment capacity;
3. resolves agents, device types, exact device batches, profile rows, and the
   network block;
4. checks numerical domains and derives immutable shapes and metadata;
5. constructs the learner and JIT entry points.

At runtime a transition uses this fixed order:

```text
agent actions
→ passive and controllable device physics
→ device-to-agent meter aggregation
→ network solve
→ next physical/network/profile state
→ cost and constraint signals
→ reward
→ termination
→ next observations
→ horizon truncation and discount
```

The core environment never auto-resets. The runner decides when a finished
environment receives a new episode.

## Exact-size heterogeneity

SAGEflex does not pad all physical devices into one universal state type.
Construction groups compatible blocks by exact PyTree, leaf shape, dtype, and
action signature. JAX then vmaps each homogeneous group and scatters the
results into the configured physical layout.

Learner execution groups are separate from device groups. Agents may batch
together when their observation signature, action signature, and selected
network architecture are compatible. Parameter sharing is a separate choice.
Agents in the same execution group do not necessarily share parameters.

The built-in IPPO learner uses its configured actor and critic architectures
across execution groups. Input/output widths follow each group's specs;
it does not select a separate architecture for each agent.
The [MAPPO example](../tutorials/2_09_training_distnet_mappo_heterogeneous.ipynb)
shows how action sizes and parameter sharing affect the execution groups.

## Static and dynamic values

Static values include device layout, action dimensions, model architecture,
episode length, network topology, and PyTree structure. Changing them normally
creates a different compiled program. Dynamic values include PRNG keys,
current physical state, action arrays, and the current profile timestep.

Every runtime value crossing a JAX boundary has a fixed PyTree structure. A
custom state update may change leaf values, but not the tree, shape, or dtype.

## Next step

Read {doc}`scientific-semantics` before interpreting a metric, or see
[how to reset and step an environment](../reference/environment-contract.md#minimal-reset-and-step).
