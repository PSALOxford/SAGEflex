# Benchmarks

## Sparse AC power flow

At batch size 100, SAGEflex’s JAX-native solver outperforms NVIDIA cuDSS
on all 24 transmission and 48 distribution networks with fully converged
results. Geometric mean speedups are **1.55×** and **1.26×**, respectively,
on an NVIDIA RTX PRO 5000 Blackwell.

[Compare the solvers](power-flow-solvers.md) ·
[Power flow and gradient timings on three GPUs](sparse-solver-timings.md) ·
[Check network coverage](network-coverage.md)

## Training throughput

With ten parallel environments, Trainer JIT achieves 14.38×, 1.61× and
1.35× the throughput of Host bridge in HEMS, DistNetEnv and TransDistNetEnv,
respectively. SAGEflex defaults to Update JIT, allowing logging after each
update.

At 3,000 agents, SAGEflex achieves 817.5×, 788.1× and 625.9× the throughput
of EPyMARL with 100 persistent CPU workers on the IEEE 14-bus, IEEE 118-bus
and 2,224-bus GB networks, respectively. CPU throughput includes startup time
and steps from partial rollouts. GPU timing starts after warmup.

[Compilation and worker experiments](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_1) ·
[JAX execution](../concepts/jax-execution.md)

## Policy learning

GradMAP reduces validation cost and constraint violations in fewer
environment steps than IPPO, MAPPO and QMIX across all three environments.
The comparison uses three training seeds.

[Learning experiments](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_3) ·
[Policy animations](policy-gallery.md)

## Fleet control

Using four GH200 GPUs, SAGEflex trained 1,020,000 agents without parameter
sharing on a [1,024,206-node network](../_static/gallery/million_agents_topology.png).
[Training](../_static/gallery/million_agents.json) took **1.82 hours** for
400 updates (614,400 environment steps), excluding compilation and warmup.

Across 31 test days, mean daily cost fell by **12.57%** and aggregate
normalised constraint violation fell by **88.34%** relative to the naive baseline.

[Fleet experiment](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_4) ·
[Training curves](../_static/gallery/million_agents_training.png)

## Reproduce a result

The [experiment guide](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/PAPER.md)
lists the inputs and commands for each case study. Use each project’s
`visualisation/plot.ipynb` to plot your measurements.

```{toctree}
:hidden:
:maxdepth: 1

power-flow-solvers
sparse-solver-timings
network-coverage
policy-gallery
methodology
hardware-variation
joint-constraints
coupled-gradmap
multiple-feeders
```
