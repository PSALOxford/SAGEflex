---
html_theme.sidebar_secondary.remove: true
---

# Grid-edge flexibility at scale

::::{container} sf-intro
SAGEflex combines multi-agent learning with
[differentiable sparse AC power flow in native JAX](concepts/sparse-power-flow.md), supporting large-scale learning-based power grid solution on different hardware platforms, including CPU, NVIDIA/AMD GPU, TPU, etc.

:::{container} sf-actions
[Quickstart](quickstart.md)
[Browse tutorials](tutorials/index.md)
:::
::::

:::{figure} /_static/gallery/million_agents_topology.png
:class: sf-topology
:alt: 120 IEEE8500 feeders connected to one high-voltage bus, with one feeder enlarged below.
:width: 100%

[A million agents on a million-node network (120 coupled IEEE8500 feeders)](reproducibility/index.md#fleet-control)
:::

## JAX-native differentiable sparse AC power flow

::::{container} sf-example
:::{container} sf-instructions
The solver uses native JAX for both AC power flow and its gradients through implicit differentiation.
It has no dependency on CUDA or cuDSS. You can target CPUs,
AMD and NVIDIA GPUs, and TPUs through [JAX backends](installation.md#choose-a-backend).

In the paper’s batched forward tests, **native JAX was faster than cuDSS
on average** for both transmission and distribution networks.

[Solve a network](how-to/solve-power-flow.md) · [Compare solvers](reproducibility/power-flow-solvers.md)
:::

```python
from sageflex.networks import DistributionNetwork

grid = DistributionNetwork.create(network_name="ieee13")
flow = grid.solve_pf()
print(flow.status.converged)
print(flow.measurements.bus_voltage_pu)
```
::::

## Train your first policy

::::{container} sf-example
:::{container} sf-instructions
[Install SAGEflex](installation.md) and [prepare the data](quickstart.md#2-initialise-and-verify-the-profiles).
Then run this example from the repository root.

It runs one IPPO update in a home energy management system (HEMS).
Use the saved run directory to evaluate the policy on held-out data.

[sageflex.train](reference/train.rst) · [Algorithms](reference/algorithms.md) · [API reference](reference/index.md)
:::

```python
import sageflex

config = sageflex.load_config("conf/hems/ippo_smoke_2node.py")
training = sageflex.train(config)
sageflex.evaluate(training.run_directory)
```
::::

## Three scales of grid control

::::{container} sf-scales
:::{figure} /_static/paper/grid-scales.svg
:alt: A site with four devices, a distribution feeder with three sites, and a shared transmission grid.
:width: 100%
:::

:::{container} sf-choices
[TransDistNetEnv](concepts/representative-environments.md#transdistnetenv)\
Charging on one feeder and discharging on another can relieve the same transmission line.

[DistNetEnv](concepts/representative-environments.md#distnetenv)\
A battery near the end of a feeder can have a larger effect on voltage than one upstream.

[HEMS](concepts/representative-environments.md#hems)\
Devices behind a shared connection have a common import and export limit.

[Compare dispatch](concepts/representative-environments.md#battery-dispatch) · [Policy animations](reproducibility/policy-gallery.md#hems)
:::
::::

## Watch a policy in operation

::::{container} sf-study
:::{container} sf-findings
Follow GradMAP through a selected test day on IEEE13. Node colours
show the worst phase voltage. Line width shows how much current each
branch carries relative to its rating.

Compare mean battery SOC with the tariff, node voltage range and
peak line loading as the batteries charge and discharge.

[Replay a saved policy](evaluation.md#animate-a-saved-policy) ·
[More animations](reproducibility/policy-gallery.md)
:::

:::{figure} /_static/gallery/ieee13.gif
:alt: IEEE13 battery dispatch, node voltage range and peak line loading on a held-out day.
:width: 100%

[IEEE13 with battery storage, demand and solar](reproducibility/policy-gallery.md#ieee13)
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

Get started <installation>
Fundamentals <concepts/representative-environments>
Tutorials <tutorials/index>
API reference <reference/index>
Benchmarks <reproducibility/index>
```
