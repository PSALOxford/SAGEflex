# Benchmarks

Use the paper’s case studies to distinguish three questions: how fast
the solver runs, how many samples a policy needs and how large a network
fits on the available hardware.

Historical JSON downloads replace each workstation's home directory with
`~/`. The measurements are unchanged. Use the original archived files for
byte-level verification.

## Sparse AC power flow

At batch size 100, the native JAX solver was faster than cuDSS on all
24 transmission and 48 distribution networks with fully converged results.
At batch size 1, cuDSS was faster on five of the 74 matched networks.

[Compare the solvers](power-flow-solvers.md) ·
[Power flow and gradient timings on three GPUs](sparse-solver-timings.md) ·
[Check network coverage](network-coverage.md)

## Training throughput

Passing actions and observations through host memory at every step slows
training. Compiling the rollout keeps these exchanges on the GPU.
SAGEflex also compiles the loss and optimiser step with the rollout.

With ten parallel environments, compiling the full trainer increased
throughput over the host bridge by 14.38× in HEMS, 1.61× in DistNetEnv
and 1.35× in TransDistNetEnv.

With 3,000 agents and 100 parallel environments, SAGEflex processed
817.5×, 788.1× and 625.9× as many steps per second as EPyMARL on case14,
case118 and GBnetwork, respectively. The 100 CPU workers did not finish
a full rollout in 300 seconds. Their rates include startup and partial
rollouts. The GPU rates count completed steps after warmup.

[Compilation and worker experiments](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_1) ·
[JAX execution](../concepts/jax-execution.md)

## Policy learning

In all three environments, GradMAP reduced validation cost and
constraint violations in fewer environment steps than IPPO, MAPPO
and QMIX. On held-out days, GradMAP reduced cost relative to IPPO by
22.58% in HEMS, 22.74% in DistNetEnv and 27.49% in TransDistNetEnv.
Each figure averages the paired percentage reductions over three seeds.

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

The [training and evaluation record](../_static/gallery/million_agents.json)
covers 400 updates and 614,400 environment steps in **1.82 hours**
(93.57 steps per second). This includes runner overhead and excludes
setup, compilation and warmup. The training curve ends at 1.80 hours
because it sums only the update intervals.

Across 31 held-out days, the final policy reduced mean daily cost by
**12.57%** and aggregate normalised constraint violation by **88.34%**
relative to a controller issuing zero commands. Both used native LU and
completed all power flows. These results use one training seed.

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
