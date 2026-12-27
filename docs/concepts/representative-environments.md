# Representative environments

SAGEflex provides a common interface for local sites, individual distribution
networks and coupled transmission and distribution networks.

:::{figure} /_static/paper/grid-scales.svg
:class: sf-paper
:width: 100%
:alt: Devices share a site connection. Sites share a distribution network. Distribution networks share a transmission network.

Three scales of grid-edge coordination in SAGEflex. Lines connect buses
(circles). Red rings mark voltage limits. Red lines mark line flow limits.
:::

## HEMS

HEMS (home energy management system) coordinates devices behind a shared
point of common coupling (PCC). The only coupling among agents comes from
the shared PCC import and export limits. The same formulation applies to
electric vehicle charging stations and commercial buildings when the internal
network state can be neglected.

[Train GradMAP with a shared PCC](../tutorials/2_04_training_hems_gradmap.ipynb)

## DistNetEnv

DistNetEnv connects sites along a local distribution network. It solves
unbalanced three-phase AC power flow for the voltages at each node and the
flows over each line. The default network constraints are the upper and
lower voltage limits at each node.

[Train GradMAP on a distribution network](../tutorials/2_08_training_distnet_gradmap.ipynb)

## TransDistNetEnv

TransDistNetEnv connects several distribution networks to a common
transmission network. It models the transmission–distribution connection
points as PV buses with fixed voltage magnitudes. It solves each distribution
network first, then passes its net active power demand to the transmission
power flow solver.

Each bus is represented by a single electrical node in balanced transmission
networks and by one electrical node per modelled phase (up to three) in
unbalanced distribution networks.

[Train GradMAP on coupled networks](../tutorials/2_13_training_transdistnet_gradmap.ipynb)

## Battery dispatch

The three environments illustrate how network constraints lead to different
dispatch patterns for three batteries.

:::{figure} /_static/paper/battery-dispatch.png
:class: sf-paper
:width: 100%
:alt: The batteries respond similarly in HEMS, by different amounts in DistNetEnv and in opposite directions in TransDistNetEnv.

Battery dispatch on the first test day for policies trained with and
without the grid penalty. Positive power means charging. Below the battery
panels, the columns show PCC power, voltage by phase and line current as a
percentage of its limit. Bands span the monitored nodes or lines. Red
shading shows where a limit is exceeded.
:::

- In **HEMS**, the shared PCC import/export limit leads to similar shifts
  in the charging and discharging patterns of all three batteries.
- In **DistNetEnv**, downstream batteries B and C increase their midday
  charging power more than the upstream battery A in response to the voltage limit.
- In **TransDistNetEnv**, battery A changes little at midday. B and C respond
  to the line current limit in opposite directions. B shifts towards charging
  and C towards discharging.

[Environment parameters](../reference/environments.md) ·
[Power flow inputs](../reference/networks.md) ·
[Experiment code](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/environment_coupling)

```{toctree}
:hidden:
:maxdepth: 1

Coordination problem <scientific-semantics>
Software architecture <mental-model>
Compiled execution <jax-execution>
Sparse AC power flow <sparse-power-flow>
Profile data <profiles>
```
