# Representative environments

Three batteries see the same tariff. Should they charge at the same time?
The answer depends on where they connect to the grid and which limit they
share.

:::{figure} /_static/paper/grid-scales.svg
:class: sf-paper
:width: 100%
:alt: Devices share one site connection. Several sites share a feeder. Several feeders share a transmission network.

Read from the bottom up. A red circle marks a voltage limit. A red segment
marks a line flow limit. The examples below focus on feeder voltage and
transmission line current.
:::

## HEMS

Use a home energy management system (HEMS) when several devices share one
point of common coupling (PCC). Only their **net power** crosses this
connection. HEMS does not solve for voltages or line currents.

Here, three sites share a point of common coupling (PCC). The export limit restricts how much
solar power they can sell together. At peak solar output, the batteries
increase their charging power by similar amounts. This reduces exports
through the PCC.

[Train GradMAP with a shared PCC](../tutorials/2_04_training_hems_gradmap.ipynb)

## DistNetEnv

Use DistNetEnv when **location on a feeder** matters. It solves unbalanced
three-phase AC power flow. Charging a battery changes the voltage at its
own connection and at other buses along the feeder.

On the IEEE13 feeder, battery A connects upstream at bus 632. Batteries B
and C connect at buses 675 and 680 on separate downstream branches. All
three connect to phase A. With a voltage penalty, B and C increase their
midday charging more than A. On the first test day, the voltage range
narrows from 0.921–1.081 p.u. to 0.965–1.046 p.u.

[Train GradMAP on a distribution feeder](../tutorials/2_08_training_distnet_gradmap.ipynb)

## TransDistNetEnv

Use TransDistNetEnv when **several feeders share a transmission network**.
It solves each feeder first. At each connection bus, the feeder’s active
power replaces the fixed active load in the transmission model. The
transmission voltages do not feed back into the feeder solves.

In this example, three IEEE13 feeders connect to buses 7, 21 and 30 of
case30. The congested line connects buses 21 and 22. Around noon,
battery B shifts towards charging and C towards discharging. A barely
changes. On the first test day, peak line loading falls from 129.0% to
99.8% of the rating. Some violations remain on other days.

[Train GradMAP on coupled networks](../tutorials/2_13_training_transdistnet_gradmap.ipynb)

## Battery dispatch

Each column compares two GradMAP policies on the first test day. Within
each pair, training changes only the penalty for the selected grid limit.
Both simulations still compute the physical quantities and report violations.

:::{figure} /_static/paper/battery-dispatch.png
:class: sf-paper
:width: 100%
:alt: With a grid penalty, three batteries respond alike at a shared PCC, by different amounts on a feeder, and in opposite directions on separate feeders.

Positive battery power means charging. Solid lines show the policy trained
with the penalty. Dashed lines show the comparison policy. The bands span
monitored nodes or line ends. Red shading marks violations.
:::

Compare policies **within a column**. The batteries have the same power
and energy ratings in each case. Each site has 450 kW
of solar capacity in DistNetEnv and 600 kW in the other two environments.
All six runs use seed 42 for initialisation and data order.
The coupled case scales the feeder imports at the transmission interface.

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
