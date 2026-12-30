---
html_theme.sidebar_secondary.remove: true
---

# Grid-edge flexibility at scale

::::{container} sf-intro
SAGEflex is an accelerator-agnostic platform built on open-source JAX.
It combines multi-agent learning with [differentiable AC power flow](concepts/sparse-power-flow.md)
for grid-edge flexibility coordination. Each agent selects power commands
for the devices it manages. The power network couples their decisions.

:::{container} sf-actions
[Install](installation.md)
[Learn](tutorials/index.md)
[Develop](reference/cli.md#research-projects)
[Reproduce](reproducibility/index.md)
:::
::::

:::{figure} /_static/gallery/million_agents_topology_portrait.png
:class: sf-topology
:alt: 120 IEEE8500 distribution networks share a high voltage bus. The inset shows one distribution network.
:width: 100%

[Using four GH200 GPUs, SAGEflex trained 1,020,000 agents without parameter sharing on a 1,024,206-node network in 1.82 hours.](reproducibility/index.md#fleet-control)
:::

## JAX-native sparse AC power flow

::::{container} sf-example
:::{container} sf-instructions
SAGEflex solves AC power flow for balanced transmission networks and
unbalanced three-phase distribution networks. It differentiates the
power flow equations implicitly at the converged solution.

On an NVIDIA RTX PRO 5000 Blackwell at batch size 100, geometric mean
speedups over NVIDIA cuDSS were **1.55×** for transmission and **1.26×**
for distribution.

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

:::{literalinclude} quickstart.py
:language: python
:start-at: import sageflex
:end-before: figure =
:::
::::

## Three scales of grid-edge coordination

::::{container} sf-scales
:::{figure} /_static/paper/grid-scales.svg
:alt: Devices share a site connection. Sites share a distribution network. Distribution networks share a transmission network.
:width: 100%
:::

:::{container} sf-choices
[TransDistNetEnv](concepts/representative-environments.md#transdistnetenv)\
Shared transmission line flow and voltage limits couple decisions across distribution networks.

[DistNetEnv](concepts/representative-environments.md#distnetenv)\
Sites along a distribution network share node voltage constraints.

[HEMS](concepts/representative-environments.md#hems)\
Devices share import and export limits at a point of common coupling (PCC).

[Compare dispatch](concepts/representative-environments.md#battery-dispatch) · [Policy animations](#watch-a-policy-in-operation)
:::
::::

## Watch a policy in operation

:::::{container} sf-replays
::::{container} sf-study
:::{container} sf-findings
**Sharing a grid connection**

In this example, three homes share a PCC. GradMAP schedules batteries,
heat pumps and a generator. PCC power is their combined net import or export.

[Explore the HEMS example →](reproducibility/policy-gallery.md#hems)
:::

[<video muted playsinline preload="none" poster="_static/gallery/hems.png" src="_static/gallery/hems.mp4" aria-label="HEMS dispatch and total PCC power"></video>](reproducibility/policy-gallery.md#hems)
::::

::::{container} sf-study
:::{container} sf-findings
**Battery dispatch at ten sites**

In this example, each site has a battery and solar panels.
Compare mean battery state of charge with the tariff.

Node colours show the worst phase voltage. Line width shows loading
relative to the current rating.

[Explore the IEEE 13-bus example →](reproducibility/policy-gallery.md#ieee13)
:::

[<video muted playsinline preload="none" poster="_static/gallery/ieee13.png" src="_static/gallery/ieee13.mp4" aria-label="IEEE 13-bus battery dispatch, node voltage range and line loading"></video>](reproducibility/policy-gallery.md#ieee13)
::::

::::{container} sf-study
:::{container} sf-findings
**Preheating before peak prices**

GradMAP schedules heat pumps across 60 sites on the IEEE 123-bus network.
Compare heat pump power with the tariff at 16:00.

Indoor temperatures rise before the peak tariff period and fall during it.

[Explore the IEEE 123-bus example →](reproducibility/policy-gallery.md#ieee123)
:::

[<video muted playsinline preload="none" poster="_static/gallery/ieee123.png" src="_static/gallery/ieee123.mp4" aria-label="IEEE 123-bus heat pump power and indoor temperature"></video>](reproducibility/policy-gallery.md#ieee123)
::::

::::{container} sf-study
:::{container} sf-findings
**Transmission and distribution**

GradMAP coordinates nine sites across three IEEE 13-bus distribution
networks connected to the Case30 transmission network.

The transmission and distribution networks have separate voltage and
line loading limits.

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
Contributors <contributors>
Citing SAGEflex <citing>
```
