# SAGEflex

SAGEflex is a multi-agent reinforcement learning (MARL) research project focused
on the coordination of grid-edge flexibility across system scales. Built on top
of [JaxMARL](https://jaxmarl.foersterlab.com), the project explores how distributed energy resources can be
controlled cooperatively using modern reinforcement learning methods, with an
emphasis on scalability, composability, and reproducibility.

The core motivation behind SAGEflex is to study how decisions made at the grid
edge (e.g. households, devices, or aggregations of flexible loads) can be
coordinated effectively to achieve system-level objectives such as reliability,
efficiency, and cost reduction, while respecting local constraints and partial
observability.

## Environments

SAGEflex provides customized JaxMARL environment blocks that can be composed to
create your own environment. Currently, the following environments are provided
to capture different levels of abstraction and control granularity:

1. **Distribution network environments**: These model grid-level interactions and
   constraints using power flow representations.
2. **HEMS - Home Energy Management System**: These model individual households
   with flexible assets (e.g. storage, controllable loads) and can be used to
   study decentralised decision-making and coordination across many homes. There
   are two versions of this environment: `hems_discrete` with a discrete action
   space and `hems_continuous` with a realistic continuous action space.

## Algorithms

SAGEflex is currently focused on a small, well-defined set of algorithms to ensure clarity and reproducibility.

1. **Independent Proximal Policy Optimisation (IPPO)**: Each agent learns its own policy using PPO, treating other agents as part of the environment. Agents maintain independent actor and critic networks and are trained in parallel via JAX vectorisation.

2. **Multi-Agent PPO (MAPPO)**: A centralised-critic variant of PPO available in two flavours:
   - `mappo_homo` — a single shared critic that receives the concatenated global observation and broadcasts one value estimate to all agents.
   - `mappo_het` — a shared-weight critic that receives a per-agent view of the global observation (concatenation of the full state, local observation, and a device-type one-hot encoding), enabling heterogeneous agents to be handled with a single network.

3. **Primal-Dual MARL** (`primal_dual_marl`): A constrained MARL trainer that wraps either IPPO or MAPPO (selectable via `policy_variant`) and adds explicit constraint handling through Lagrangian relaxation. Dual variables (Lagrange multipliers) are updated by projected subgradient ascent after each outer iteration, driving constraint violations towards zero over training. The algorithm supports:
   - Per-agent constraints (e.g. device operating limits) with per-type dual variables.
   - Global constraints (e.g. network-level voltage or power limits) with a single dual variable per constraint.
   - A `dual` mode where multipliers are learned online, and a `fixed` mode where penalty coefficients are held constant throughout training.
   - Configurable learning rates per constraint, allowing selective enforcement of individual constraints.

## Project Goals

The main goals of SAGEflex are to:

- Provide a flexible research platform for MARL applied to grid-edge coordination
- Enable systematic comparison between different environment abstractions and control formulations
- Support reproducible experimentation using modern JAX-based tooling
- Bridge the gap between theoretical MARL research and applied energy system problems

## Status

SAGEflex is under active development. APIs, environments, and experiment configurations may change as the project evolves.

## Quickstart

After {doc}`installation`, train the bundled CPU smoke experiment:

```bash
sageflex train conf/ippo_hems_smoke_2node.py
```

The Python entry is three lines:

```{literalinclude} quickstart.py
:language: python
```

Training validates the configured dataset before JAX compilation and writes
the checkpoint, metric history, and figures under `outputs/`. See
{doc}`training` for evaluation.

To create training data, start with the
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md), then review the
[Runtime Data Validation](data-validation.md) contract.

```{toctree}
:maxdepth: 1
:caption: Getting Started
:hidden:

installation
training
data-validation
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/index
```

```{toctree}
:maxdepth: 1
:caption: Developer Guide
:hidden:

contributing
architecture-roadmap
api-stability
architecture/adr/001-environment-transition-protocol
architecture/adr/template
architecture/certifications/hems-v0-action-v1
```

```{toctree}
:maxdepth: 1
:caption: API Reference
:hidden:

autoapi/index
```
