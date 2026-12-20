---
html_theme.sidebar_secondary.remove: true
---

# Grid-edge flexibility at scale

::::{container} sf-intro
SAGEflex combines multi-agent learning with
[differentiable sparse AC power flow in native JAX](concepts/sparse-power-flow.md), so you can train grid controllers on CPUs, NVIDIA and AMD GPUs, or Google TPUs.

:::{container} sf-actions
[Install](installation.md)
[Learn](tutorials/index.md)
[Develop](reference/cli.md#research-projects)
[Reproduce](reproducibility/index.md)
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
[Install SAGEflex](installation.md) and run this example in an empty folder.
It prepares three sites with a shared grid connection and trains an IPPO
policy for two updates. Evaluate the saved policy on held-out days.

[CPU quickstart](quickstart.md) · [sageflex.train](reference/train.rst) · [Algorithms](reference/algorithms.md) · [API reference](reference/index.md)
:::

```python
import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, IPPO, training_updates=2, num_parallel_envs=4)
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

[Compare dispatch](concepts/representative-environments.md#battery-dispatch) · [Policy animations](#watch-a-policy-in-operation)
:::
::::

## Watch a policy in operation

:::::{container} sf-replays
::::{container} sf-study
:::{container} sf-findings
**Three homes, one connection**

Three homes share a point of common coupling (PCC). Follow GradMAP as
it charges batteries, runs heat pumps and dispatches a generator.

One home can export while another imports. Watch when their combined
power crosses the PCC limits.

[Explore the HEMS example →](reproducibility/policy-gallery.md#hems)
:::

[<video muted playsinline preload="none" poster="_static/gallery/hems.png" src="_static/gallery/hems.mp4" aria-label="HEMS dispatch and total PCC power"></video>](reproducibility/policy-gallery.md#hems)
::::

::::{container} sf-study
:::{container} sf-findings
**Battery dispatch at ten sites**

Each site on the IEEE 13-bus network has a battery and solar panels.
Compare mean battery state of charge with the tariff.

Watch the node colours and line widths as voltage reaches 1.049 p.u.
and peak line loading reaches 97%.

[Explore the IEEE 13-bus example →](reproducibility/policy-gallery.md#ieee13)
:::

[<video muted playsinline preload="none" poster="_static/gallery/ieee13.png" src="_static/gallery/ieee13.mp4" aria-label="IEEE 13-bus battery dispatch, node voltage range and line loading"></video>](reproducibility/policy-gallery.md#ieee13)
::::

::::{container} sf-study
:::{container} sf-findings
**Preheating before peak prices**

GradMAP schedules heat pumps across 60 sites on the IEEE 123-bus network.
Compare heat pump power with the tariff at 16:00.

Mean indoor temperature reaches 20.94 °C as the peak period begins.
By 19:00 it has fallen to 19.03 °C.

[Explore the IEEE 123-bus example →](reproducibility/policy-gallery.md#ieee123)
:::

[<video muted playsinline preload="none" poster="_static/gallery/ieee123.png" src="_static/gallery/ieee123.mp4" aria-label="IEEE 123-bus heat pump power and indoor temperature"></video>](reproducibility/policy-gallery.md#ieee123)
::::

::::{container} sf-study
:::{container} sf-findings
**Transmission and distribution**

GradMAP coordinates nine sites across three IEEE 13-bus distribution
networks connected to the Case30 transmission network.

Compare the voltage ranges against their separate limits. Peak line
loading reaches 99.5% on transmission and 96.7% on distribution.

[Explore the coupled networks →](reproducibility/policy-gallery.md#transmissiondistribution)
:::

[<video muted playsinline preload="none" poster="_static/gallery/transdistnet.png" src="_static/gallery/transdistnet.mp4" aria-label="Case30 and three IEEE 13-bus networks with separate operating limits"></video>](reproducibility/policy-gallery.md#transmissiondistribution)
::::

:::{raw} html
<div class="sf-controls" role="group" aria-label="Policy replays" hidden>
  <button class="sf-playback" type="button" aria-label="Pause"></button>
  <div class="sf-selector">
    <button type="button">HEMS</button>
    <button type="button">IEEE 13</button>
    <button type="button">IEEE 123</button>
    <button type="button" aria-label="Transmission and distribution">Tx + Dx</button>
  </div>
  <button class="sf-fullscreen" type="button" aria-label="Enter fullscreen" hidden>
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
      <path d="M3 9V3H9 M15 3H21V9 M21 15V21H15 M9 21H3V15"/>
      <path d="M3 9H9V3 M15 3V9H21 M21 15H15V21 M9 21V15H3"/>
    </svg>
  </button>
</div>
<script src="_static/policy-replays.js" defer></script>
:::
:::::

[How to read the charts](reproducibility/policy-gallery.md#read-the-charts) ·
[Replay a saved policy](evaluation.md#animate-a-saved-policy)

```{toctree}
:hidden:
:maxdepth: 2

Get started <installation>
Fundamentals <concepts/representative-environments>
Tutorials <tutorials/index>
API reference <reference/index>
Benchmarks <reproducibility/index>
```
