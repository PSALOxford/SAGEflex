# Mental model

One SAGEflex experiment resolves Python configuration and verified profile data
into a fixed-shape JAX program. The training or evaluation shell then operates
that program and writes a self-describing artifact.

```{mermaid}
flowchart LR
    C[Python config] --> B[Build and validate]
    D[Verified profile package] --> B
    B --> R[Resolved agents, devices,<br/>profiles, and network]
    R --> J[Fixed-shape JAX runtime]
    J --> L[Training or evaluation shell]
    L --> A[Run bundle:<br/>identity, metrics, policies,<br/>checkpoints, reports]
```

The diagram is a responsibility boundary. Config and files are inspected only
during host-side construction. A compiled step receives arrays and immutable
static structure; it performs no file I/O, registry lookup, or object discovery.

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
: A device that consumes policy action components. Batteries, heat pumps, and
  generators are the maintained built-ins. Their current built-in action
  dimension is one, although the device contract permits a fixed positive
  `action_dim`.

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
  source ID once for the complete run; it does not randomly remap every episode.

Scenario
: The resolved episode identity and its chronological profile slice. Scenario
  ordering is part of experiment orchestration. The low-level scenario/provider
  objects are provisional; researchers normally configure splits and consume
  `reset`/`step` rather than depend on provider internals.

State
: The dynamic fixed-shape PyTree carried between transitions. Concrete state
  fields are provisional and should be treated as opaque by generic algorithms.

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
network architecture are compatible. Parameter sharing is an explicit choice;
being in the same execution group does not by itself imply shared parameters.

## Static and dynamic values

Static values include device layout, action dimensions, model architecture,
episode length, network topology, and PyTree structure. Changing them normally
creates a different compiled program. Dynamic values include PRNG keys,
current physical state, action arrays, and the current profile timestep.

Every runtime value crossing a JAX boundary has a fixed PyTree structure. A
custom state update may change leaf values, but not the tree, shape, or dtype.

## Next step

Read {doc}`scientific-semantics` before interpreting a metric, or follow
{doc}`../tutorials/01_env_blocks_tutorial` to see these objects in a runnable
example.
