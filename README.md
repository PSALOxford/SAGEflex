<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/sageflex-logo-dark.svg">
    <img src="docs/_static/brand/sageflex-logo-light.svg" alt="SAGEflex" width="640">
  </picture>
</p>

<p align="center">
  <strong>SAGEflex: A Platform for Scalable Agent-based Grid-Edge Flexibility</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"></a>
  <a href="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml"><img src="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue" alt="Windows, macOS, and Linux">
</p>

<p align="center">
  <a href="docs/index.md">Documentation</a> ·
  <a href="docs/installation.md">Installation</a> ·
  <a href="docs/tutorials/index.md">Tutorials</a> ·
  <a href="docs/reference/index.md">API reference</a> ·
  <a href="demonstration_projects/PAPER.md">Paper experiments</a>
</p>

SAGEflex combines multi-agent learning with **differentiable sparse AC power
flow in native JAX**. Train controllers for batteries, heat pumps and generators,
or [use the solver on its own](#quickstart).

[IPPO, MAPPO and QMIX](docs/reference/algorithms.md) learn from sampled
transitions. GradMA and GradMAP also use gradients of the environment
with respect to device actions.

## Key features

### Grid control at three scales

Three batteries see the same electricity price. Should they charge at the same time?

<p align="center">
  <img src="docs/_static/paper/grid-scales.svg" width="540" alt="From bottom to top: devices share a site connection, sites share a feeder, and feeders share a transmission grid. Red circles mark voltage limits and red lines mark flow limits.">
</p>

| Environment | What changes the dispatch? |
| --- | --- |
| `HEMS` | Charging together can keep solar exports below a shared connection limit. |
| `DistNetEnv` | Charging near the end of a feeder can affect voltage more than charging upstream. |
| `TransDistNetEnv` | Charging on one feeder and discharging on another can relieve the same congested transmission line. |

[Compare the three batteries with and without grid penalties](docs/concepts/representative-environments.md#battery-dispatch).

### End-to-end JIT compilation

JAX [compiles the rollout and learner update](docs/concepts/jax-execution.md).
No data transfer to the host is needed at each simulation step.
Multiple GPUs split the batch by environment, keeping all agents and the
full grid together.

### JAX-native differentiable sparse AC power flow

The default sparse direct solver computes power flows and implicit
gradients for balanced transmission grids and unbalanced three-phase feeders.

The solver has no CUDA or cuDSS dependency. It targets CPUs, AMD and NVIDIA
GPUs, and TPUs through [JAX backends](docs/installation.md#choose-a-backend).
[Double precision support](docs/concepts/sparse-power-flow.md#hardware-and-precision) varies by backend.

At batch size 100, **native JAX was faster than cuDSS on all 72 matched
networks** on an RTX PRO 5000 Blackwell. The [geometric mean speedups](docs/reproducibility/power-flow-solvers.md)
were **1.55× for transmission** and **1.26× for distribution**. On the
largest networks, the same solver was 13.57× faster than pandapower and
9.76× faster than OpenDSS, each using 100 persistent CPU workers.

## Training a million agents on a million-node network

GradMAP trained **1,020,000 agents** without parameter sharing on a
**1,024,206-node network**. Four NVIDIA GH200 GPUs completed **400 updates**
(614,400 environment steps across 16 parallel environments) in **1.82 hours**.
This includes runner overhead and excludes setup, compilation and warm-up.

<p align="center">
  <img src="docs/_static/gallery/million_agents_topology.png" width="610" alt="120 IEEE8500 feeders connected to one high-voltage bus, with one feeder enlarged below.">
</p>

*All 120 IEEE8500 feeders share one high-voltage bus. The rings show the
layout, not electrical connections.*

Across 31 held-out days, GradMAP reduced mean daily cost by **12.57%** and
the sum of normalised constraint violations by **88.34%** relative to the
naive controller. This run used one training seed. Some violations remained.

[Experiment setup](demonstration_projects/case_study_4/README.md#cs4-local-and-remote) ·
[Training curves](docs/_static/gallery/million_agents_training.png) ·
[Measurements and figure sources](docs/_static/gallery/million_agents.json)

## Quickstart

[Install SAGEflex](docs/installation.md) for your CPU, NVIDIA GPU, AMD GPU or Google TPU.

### Solve IEEE13 and differentiate slack power

Scale the active and reactive power of all wye and delta loads by the same
factor. At `scale = 1`, `power_kW` is the active power supplied at the slack
bus, including network losses. `sensitivity` is its derivative with respect
to this single load multiplier.

```python
import jax
from sageflex.networks import DistributionNetwork

grid = DistributionNetwork.create(network_name="ieee13")
wye_kVA = grid.feeder.base_sw / 1000
delta_kVA = grid.feeder.base_sd / 1000

def feeder_import(scale):
    flow = grid.solve_pf(
        wye_load_kVA=wye_kVA * scale,
        delta_load_kVA=delta_kVA * scale,
    )
    return flow.slack_p_kW

power_kW, sensitivity = jax.value_and_grad(feeder_import)(1.0)
print(power_kW, sensitivity)
```

Increasing all loads by 1% raises imports by approximately
`0.01 * sensitivity`, or 35.5 kW at this operating point.

### Train and evaluate a policy

After [installing SAGEflex](docs/installation.md), run this example in an
empty directory. The example creates the profiles and saves a configuration
for evaluation and checkpoint resume.

```python
import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, IPPO, training_updates=2, num_parallel_envs=4)
training = sageflex.train(config)
sageflex.evaluate(training.run_directory)
```

### Start a research project

```shell
sageflex init my-project
sageflex init --list-demos
sageflex init my-study --demo ev_charging
sageflex init paper --demos
```

The first command creates a blank project. The other commands list or
create demonstration projects. See the
[CLI reference](docs/reference/cli.md#research-projects) for the project
structure and the [paper guide](demonstration_projects/PAPER.md) for
input data and hardware.

## Policy visualisation

Watch GradMAP control ten battery sites on the IEEE 13-bus distribution network.
Node colours show the worst phase voltage. Line width shows loading relative
to the current rating. Follow the node voltage range, peak line loading,
tariff and capacity-weighted mean battery SOC over one selected test day.

![IEEE13 battery dispatch, node voltage range, peak line loading, tariff and mean battery SOC](docs/_static/gallery/ieee13.gif)

[HEMS](docs/_static/gallery/hems.gif) ·
[IEEE123](docs/_static/gallery/ieee123.gif) ·
[Transmission and distribution](docs/_static/gallery/transdistnet.gif) ·
[Gallery settings and interpretation](docs/reproducibility/policy-gallery.md) ·
[Render a dispatch GIF](docs/evaluation.md#animate-a-saved-policy)

The training tutorials and gallery use the same SAGEflex animation API.
For a compatible run, use

```python
import sageflex

animation = sageflex.animate_run("results/runs/<run>", save_path="dispatch.gif")
```

## Tutorials

1. [Plot and verify the default dataset and HEDGE profiles](docs/tutorials/1_dataset.ipynb).
2. [Train IPPO, MAPPO, QMIX or GradMAP](docs/tutorials/index.md#2-train-a-policy) and [compare parameter sharing strategies](docs/tutorials/2_09_training_distnet_mappo_heterogeneous.ipynb).
3. [Tune MAPPO learning rates and batch sizes](docs/tutorials/3_tuning_distnet_mappo.ipynb).
4. [Build an EV charging experiment with MADDPG](docs/tutorials/4_customisation.md) in the [EV charging project](demonstration_projects/ev_charging/README.md).
5. [Batch power flows and gradients for distribution and transmission grids](docs/tutorials/5_standalone_power_flow.ipynb).

## Citation

If you use SAGEflex in your research, please cite the preprint and report
the software version or commit you used. See [CITATION.cff](CITATION.cff)
for the citation metadata.

```bibtex
@unpublished{zhou_sageflex,
  title  = {{SAGEflex: A Platform for Scalable Agent-based Grid-Edge Flexibility}},
  author = {Zhou, Yihong and Cope, Dylan and Zeng, Hongtai and Dasgupta, Abhishek
            and Briant, James and Foerster, Jakob and Morstyn, Thomas},
  note   = {Preprint, University of Oxford}
}
```

## Contributing

See the [developer guide](docs/contributing.md) for tests, documentation
builds and contribution guidelines.

## Licence

SAGEflex is licensed under the [Apache License 2.0](LICENSE), which permits
both commercial and non-commercial use of the software.

The datasets distributed with SAGEflex are subject to their respective
licences and terms of use. Users are responsible for verifying that their
intended use, including commercial use, complies with the applicable terms
and for obtaining any necessary permissions.

See [Data Licences and Attribution](src/sageflex/examples/datasets/realistic_default/DATA_LICENSES.md)
for details.
