# Start here

SAGEflex (Scaling-up Agents-based Grid-Edge Flexibility) is a pre-1.0 research
platform for multi-agent control experiments with JAX.

## What SAGEflex is for

Configure:

- which agents control which batteries, heat pumps, or generators;
- which passive demand and solar profiles affect each meter;
- whether meters share a copper plate, a distribution feeder, or a coupled
  transmission--distribution model;
- how actions, costs, constraint signals, rewards, and termination are defined;
- data, seeds, and the policy-selection rule.

Each run records these settings and the source revision.

Built-in environments cover HEMS, three-phase distribution, and one-way
coupled transmission--distribution. See {doc}`../reference/algorithms` for
supported learners and their requirements.

## What SAGEflex does not claim

SAGEflex is not a production energy-management system, protection system, or
formal safety verifier. A small constraint violation in an empirical rollout
is not a proof of safety. Fixed penalties and primal-dual updates affect a
learning objective; they do not shield actions or guarantee feasibility.

Identical source, data, and seeds also do not imply bitwise-identical GPU
training. The run bundle records the experimental identity, while floating-
point reduction order and XLA kernel selection may still vary by backend.

## Choose your next page

| Goal | Page |
| --- | --- |
| Install on CPU, CUDA, or TPU | {doc}`../installation` |
| Complete one small local run | {doc}`../quickstart` |
| Understand agents, devices, profiles, and networks | {doc}`../concepts/mental-model` |
| Interpret reward, cost, and constraint values | {doc}`../concepts/scientific-semantics` |
| Look up a command or public type | {doc}`../reference/index` |
| Reproduce or assess a reported result | {doc}`../reproducibility/index` |

```{note}
SAGEflex is currently version 0.1.0. Public and provisional interfaces are
listed separately in the {doc}`../api-stability` policy.
```

```{toctree}
:maxdepth: 1
:hidden:

../installation
../quickstart
```
