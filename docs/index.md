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

1. **Power Flow Environments**: These model grid-level interactions and
   constraints using power flow representations.
2. **HEMS - Home Energy Management System**: These model individual households
   with flexible assets (e.g. storage, controllable loads) and can be used to
   study decentralised decision-making and coordination across many homes. There
   are two versions of this environment: `hems_discrete` with a discrete action
   space and `hems_continuous` with a realistic continuous action space.

## Algorithms

SAGEflex is currently focused on a small, well-defined set of algorithms to ensure clarity and reproducibility.

1. **Independent Proximal Policy Optimisation (IPPO)**: Each agent learns its own policy using PPO, treating other agents as part of the environment.

Additional algorithms may be added in the future as the environment suite matures.

## Project Goals

The main goals of SAGEflex are to:

- Provide a flexible research platform for MARL applied to grid-edge coordination
- Enable systematic comparison between different environment abstractions and control formulations
- Support reproducible experimentation using modern JAX-based tooling.
- Bridge the gap between theoretical MARL research and applied energy system problems

## Status

SAGEflex is under active development. APIs, environments, and experiment configurations may change as the project evolves.