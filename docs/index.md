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

SAGEflex exposes the exact method in every run name:

| `algorithm` | Actor input | Critic input | Constraint weights |
|---|---|---|---|
| `ippo` | local observation | local observation | fixed penalties |
| `mappo` | local observation | centralized information | fixed penalties |
| `prdl-ippo` | local observation | local observation | learned multipliers |
| `prdl-mappo` | local observation | centralized information | learned multipliers |

IPPO and MAPPO are separate, readable algorithm modules. Primal-dual is the
shared constraint framework used by the two `prdl-*` entries; it is not a
third policy architecture. Learned multipliers follow the visible projected
update `lambda = max(0, lambda + learning_rate * violation)`.

MAPPO keeps execution decentralized: each actor sees only its own observation.
Its value network may use either all local observations plus the current local
observation, or environment global state plus the current local observation.

**Differentiable HEMS** (`differentiable_hems`) is a deliberately small
direct-gradient example. It differentiates through the certified HEMS
transition and consumes signed raw constraint margins without a PPO rollout.

All entries expose the same small `AlgorithmEntry`/`Learner`/`Policy` experiment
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

After {doc}`installation`, initialize and verify the package explicitly named
by the quickstart config, then run the CPU workflow:

```bash
uv run sageflex init-data --config conf/hems/ippo_quickstart.py
uv run sageflex verify-data data/hems --config conf/hems/ippo_quickstart.py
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
sageflex init-data --config conf/hems/ippo_smoke_2node.py
sageflex verify-data data/hems --config conf/hems/ippo_smoke_2node.py
sageflex train conf/hems/ippo_smoke_2node.py
```

The run bundle records the resolved experiment, source and dataset identities,
exact resume state, selected inference policy, and append-safe metrics. See
{doc}`training`, {doc}`evaluation`, and {doc}`sweeps-and-tracking`.

To connect your own CSV profiles, run
[Tutorial 5: Bring Your Own Data](tutorials/05_training_tutorial_2.ipynb).
Use the strict [Dataset Authoring Guide](tutorials/06_dataset_authoring.md) as
the field-by-field reference.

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
