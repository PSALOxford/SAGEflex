# SAGEflex

SAGEflex is a JAX-native multi-agent reinforcement learning (MARL) research
platform for coordinating grid-edge flexibility across system scales. Its
explicit transition protocol, exact-size typed device batches, profile schemas,
and network blocks are designed for fast experiments without hiding the
physical or learning equations behind a large framework.

The core motivation behind SAGEflex is to study how decisions made at the grid
edge (e.g. households, devices, or aggregations of flexible loads) can be
coordinated effectively to achieve system-level objectives such as reliability,
efficiency, and cost reduction, while respecting local constraints and partial
observability.

## Environments

SAGEflex exposes three built-in environment shells through the explicit
environment mapping:

1. `hems`: grouped household agents behind a typed copper-plate network;
2. `distnet`: the same device execution contract with three-phase distribution
   power flow;
3. `trans_distnet`: coupled distribution and transmission power flow.

Each config selects `action_type="discrete"` or `"continuous"`; those are two
action domains of the same environment, not separate registry names. Custom
devices, profile schemas, task logic, and network blocks are documented
extension contracts.

## Algorithms

SAGEflex is currently focused on a small, well-defined set of algorithms to ensure clarity and reproducibility.

1. **Independent Proximal Policy Optimisation (IPPO)**: the self-contained
   unconstrained learner vectorises independent actor/critic updates in JAX.

2. **Primal-Dual MARL** (`primal_dual_marl`): the constrained learner selects
   `ippo`, `mappo_homo`, or `mappo_het` through `policy_variant` and adds
   Lagrangian constraint handling. MAPPO is currently a policy variant here,
   not a separate algorithm entry. The learner supports:
   - Per-agent constraints (e.g. device operating limits) with per-type dual variables.
   - Global constraints (e.g. network-level voltage or power limits) with a single dual variable per constraint.
   - A `dual` mode where multipliers are learned online, and a `fixed` mode where penalty coefficients are held constant throughout training.
   - Configurable learning rates per constraint, allowing selective enforcement of individual constraints.

3. **Differentiable HEMS** (`differentiable_hems`): a deliberately small
   direct-gradient example differentiates through the certified HEMS transition
   and consumes signed raw constraint margins without a PPO rollout.

All three expose the same small `AlgorithmEntry`/`Learner`/`Policy` experiment
boundary. Their mathematical updates do not share an artificial base class.

## Project Goals

The main goals of SAGEflex are to:

- Provide a flexible research platform for MARL applied to grid-edge coordination
- Enable systematic comparison between different environment abstractions and control formulations
- Support reproducible experimentation using modern JAX-based tooling
- Bridge the gap between theoretical MARL research and applied energy system problems

## Status

SAGEflex is under active development. APIs, environments, and experiment configurations may change as the project evolves.

## Quickstart

After {doc}`installation`, run the bundled CPU quickstart:

```bash
uv run --locked --no-dev python docs/quickstart.py
```

The script trains a real IPPO policy, selects checkpoints on held-out
validation episodes, evaluates the selected policy on the untouched test split,
and saves both `learning.png` and a physical dispatch figure beside the run
artifacts. The Python workflow is:

```{literalinclude} quickstart.py
:language: python
```

`learning.png` keeps the training curve, validation candidates, selected
checkpoint, untouched test cost, and validation/test constraint frequencies
together. The dispatch figure then shows that selected policy's test-time
device power, battery state, agent meter exchange, network exchange, and
tariffs in physical units. Training validates the configured dataset before
JAX compilation and writes an authoritative versioned bundle under `runs/`;
both figures use that local evidence.

For the minimal cross-platform CI smoke rather than the learning demonstration:

```bash
sageflex train conf/ippo_hems_smoke_2node.py
```

The run bundle records the resolved experiment, source and dataset identities,
exact resume state, selected inference policy, and append-safe metrics. See
{doc}`training`, {doc}`evaluation`, and {doc}`sweeps-and-tracking`.

To create training data, follow the strict
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md).

```{toctree}
:maxdepth: 1
:caption: Getting Started
:hidden:

installation
training
evaluation
sweeps-and-tracking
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
releasing
benchmarks
science-baselines
architecture-roadmap
api-stability
custom-environment
custom-algorithm
custom-network-block
newcomer-issue-drafts
architecture/adr/001-environment-transition-protocol
architecture/adr/002-device-state-layout
architecture/adr/003-network-block-contract
architecture/adr/004-sibling-network-environments
architecture/adr/template
architecture/certifications/hems-v0-action-v1
architecture/certifications/hems-copper-plate-action-v2
```

```{toctree}
:maxdepth: 1
:caption: API Reference
:hidden:

autoapi/index
```
