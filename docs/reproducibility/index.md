# Benchmarks

Use the paper’s case studies to distinguish three questions: how fast
the solver runs, how many samples a policy needs and how large a network
fits on the available hardware.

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

GradMAP trained over a million controllers without sharing policy
parameters. Each GPU simulated complete copies of a network of IEEE8500
feeders. The feeders share an upstream bus. The rings in the
[network drawing](../_static/gallery/million_agents_topology.png)
show the layout, not additional electrical connections.

On held-out days, these policies reduced mean daily cost and aggregate
constraint violations relative to a controller that issued zero commands.
A zero command need not mean zero applied power.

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
Runtime archive <../benchmarks>
Learning archive <../science-baselines>
```

## Historical measurement records

The earlier [runtime](../benchmarks.md) and [learning](../science-baselines.md)
records describe their own source revisions. Do not combine them with the
paper’s measurements. The pilot studies below include negative results.

| Study | Retained evidence |
| --- | --- |
| Mild five-feeder congestion | {download}`Measurements and configurations <five-feeders.json>` |
| Seasonal congestion | {download}`Full test with no overcurrent in either arm <congestion-coordination.json>` |
| Higher background demand | {download}`Failed physical screens <congestion-demand-balance.json>` |
| Cross-season frozen B | {download}`Reduced overcurrent with SOC/cost regressions <cross-season-congestion.json>` |
