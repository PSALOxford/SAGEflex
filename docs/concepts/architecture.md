# Software architecture

SAGEflex separates learning algorithms, agents, devices and power network
models through common interfaces. Researchers can develop new learning
algorithms independently of the underlying physical models and reuse the
same device models across different problem scales.

:::{figure} /_static/paper/modules.svg
:width: 100%
:class: sf-paper sf-diagram
:alt: SAGEflex modules and their dependencies, from devices and networks to training, evaluation and visualisation.

The environment connects the physical model to the learner. You can also
[solve a network directly](../tutorials/5_standalone_power_flow.ipynb).
:::

## From a policy to a power injection

An agent manages a set of devices. For example, one agent might control
a battery and a heat pump at a commercial building. At a charging station,
each agent might control a single charger.

At each step, the policy selects commands from the agent's observation.
The device models determine the power they can deliver and update their
states. Passive devices, such as uncontrollable loads, also contribute
to the agent's net power.

The environment passes the resulting injections to the network model.
It uses the device and network states to calculate costs, constraints,
rewards and the next observations. The learner uses the resulting
trajectory to update the policy.

## Heterogeneous agents

Agents can manage different numbers and types of devices. SAGEflex groups
devices with compatible states and actions for parallel execution. It
batches policies separately, according to their observation and action
dimensions and network architecture.

Agents in the same batch can still learn independent parameters.
The [MAPPO tutorial](../tutorials/2_09_training_distnet_mappo_heterogeneous.ipynb)
compares independent policies with parameter sharing when one agent
controls two batteries.

## Custom models

The [EV charging project](../tutorials/4_customisation.md) defines a
charger, an environment with a shared import limit and a learning algorithm.
You can change the charger dynamics while keeping the same algorithm,
or compare algorithms on the same physical model.

[Add a device](../how-to/add-device.md) ·
[Define an environment](../how-to/add-environment.md) ·
[Add a network](../how-to/add-network.md) ·
[Implement an algorithm](../how-to/add-algorithm.md)
