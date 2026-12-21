# Benchmarks

Use the paper’s case studies to distinguish three questions: how fast
the solver runs, how many samples a policy needs and how large a network
fits on the available hardware.

Historical JSON downloads replace each workstation's home directory with
`~/`. The measurements are unchanged. Use the original archived files for
byte-level verification.

## Sparse AC power flow

The native JAX solver was faster than the cuDSS backend on average in
the paper’s batched forward tests, for both distribution and transmission
networks. The faster choice for an individual network depends on its
sparsity pattern and the batch size.

[Compare the solvers](power-flow-solvers.md) ·
[Power flow and gradient timings on three GPUs](sparse-solver-timings.md) ·
[Check network coverage](network-coverage.md)

## Training throughput

Passing actions and observations through host memory at every step slows
training. Compiling the rollout keeps these exchanges on the GPU.
SAGEflex also compiles the loss and optimiser step with the rollout.

The EPyMARL comparison reports environment steps per second during IPPO
training. EPyMARL counts partial rollouts and includes worker startup.
SAGEflex counts completed steps after GPU warmup. These timings do not
isolate the power flow solver.

[Compilation and worker experiments](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_1) ·
[JAX execution](../concepts/jax-execution.md)

## Policy learning

In all three environments, GradMAP reduced validation cost and
constraint violations in fewer environment steps than IPPO, MAPPO
and QMIX. This compares samples, not seconds.
Check the [battery dispatch](../concepts/representative-environments.md#battery-dispatch)
to see which physical limits changed the actions.

[Learning experiments](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_3) ·
[Policy animations](policy-gallery.md)

## Fleet control

Four GH200 GPUs trained 1,020,000 GradMAP agents without parameter sharing
on a 1,024,206-node network. The 120 IEEE8500 distribution networks share one
upstream bus. The rings in the [network drawing](../_static/gallery/million_agents_topology.png)
show their layout. Each network has its own device ratings and placements.
All 120 reuse the first network's household profile assignments and weather.

The [16 December training record](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/case_study_4/results/anchor/isambard-20261216/training.json)
reports 400 updates and 614,400 environment steps in **1.80 hours**, including
runner overhead. Compilation and warm-up took a separate 176.46 s. The curve
ends at 1.77 hours because its clock sums update intervals alone.

Over [31 held-out days](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/case_study_4/results/anchor/isambard-20261216/evaluation/paper_metrics.json),
the final policy reduced mean daily cost by **12.67%** and aggregate normalised
constraint violation by **87.59%** relative to a controller issuing zero commands.
Both used native LU. Both completed all power flows. These results use one
training seed.

[Fleet experiment](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_4) ·
[Training curves](../_static/gallery/million_agents_training.png)

## Reproduce a result

The [experiment guide](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/PAPER.md)
maps each paper figure and table to its source. Run experiments from `scripts/` and plot measurements with
`visualisation/plot.ipynb`.
Keep the [measurement protocol](methodology.md), [hardware](hardware-variation.md)
and [run files](../reference/run-artifacts.md) with the results.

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
