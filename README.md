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
  <a href="https://sageflex.readthedocs.io/">Documentation</a> ·
  <a href="https://sageflex.readthedocs.io/en/latest/installation/">Installation</a> ·
  <a href="https://sageflex.readthedocs.io/en/latest/tutorials/">Tutorials</a> ·
  <a href="https://sageflex.readthedocs.io/en/latest/reference/">API reference</a> ·
  <a href="demonstration_projects/PAPER.md">Paper experiments</a>
</p>

SAGEflex is an accelerator-agnostic platform for grid-edge flexibility
coordination. Built on open-source JAX, it combines multi-agent learning
with differentiable AC power flow.

## Key features

### Three scales of grid-edge coordination

SAGEflex provides a common interface for environments that span local sites,
individual distribution networks and coupled transmission and distribution
networks. Each agent controls one or more devices. At a charging station,
for example, several agents can schedule charging under a shared import limit.

<p align="center">
  <img src="docs/_static/paper/grid-scales.svg" width="820" alt="Devices share a site connection. Sites share a distribution network. Distribution networks share a transmission network.">
</p>

| Environment | What couples the agents? |
| --- | --- |
| `HEMS` | Import and export limits at a shared point of common coupling (PCC). |
| `DistNetEnv` | Node voltage limits along a distribution network. |
| `TransDistNetEnv` | Distribution and transmission voltage limits and transmission line flow limits. |

[Compare battery dispatch across scales](https://sageflex.readthedocs.io/en/latest/concepts/representative-environments/#battery-dispatch)
or [define a device, environment and learning algorithm](https://sageflex.readthedocs.io/en/latest/tutorials/4_customisation/).

### End-to-end GPU JIT

Jointly compiling simulation and learning increases GPU throughput by up to
**14.2×**. With 3,000 agents, SAGEflex achieves **626.3–818.9×** the throughput
of EPyMARL with 100 persistent CPU workers.
[Training throughput](https://sageflex.readthedocs.io/en/latest/reproducibility/#training-throughput)

### JAX-native sparse AC power flow

On one NVIDIA RTX PRO 5000 Blackwell GPU at batch size 1, SAGEflex is
**116×** faster than Numba-accelerated pandapower on a 70,000-bus transmission
network and **142×** faster than OpenDSS on an 853,503-node distribution network.
At batch size 100, geometric mean speedups over NVIDIA cuDSS are **1.55×**
and **1.26×** for transmission and distribution, respectively.

### Sparse implicit differentiation

At batch size 100, backpropagation of the exact AC power flow adds **15.6%** and **48.9%** to the
forward solve times on the 70,000-bus and 853,503-node networks, respectively.
[Power flow and gradient measurements](https://sageflex.readthedocs.io/en/latest/reproducibility/power-flow-solvers/)

## Training a million agents on a million-node network

Using four GH200 GPUs, SAGEflex trained **1,020,000 agents** without parameter
sharing on a **1,024,206-node network** in **1.82 hours** (400 updates,
614,400 environment steps).

<p align="center">
  <img src="docs/_static/gallery/million_agents_topology.png" width="610" alt="120 IEEE8500 distribution networks with one network enlarged in the inset.">
</p>

*The 120 IEEE8500 distribution networks share a high voltage bus connected
to the slack bus through a common source impedance, which electrically
couples all 120 networks.*

Across 31 test days, mean daily cost fell by **12.57%** and aggregate
normalised constraint violation fell by **88.34%** relative to the naive baseline.

[Experiment setup](demonstration_projects/case_study_4/README.md#cs4-local-and-remote) ·
[Training curves](docs/_static/gallery/million_agents_training.png) ·
[Measurements](docs/_static/gallery/million_agents.json)

## Quickstart

[Install SAGEflex](https://sageflex.readthedocs.io/en/latest/installation/) for your CPU, NVIDIA GPU, AMD GPU or Google TPU.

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
`0.01 * sensitivity`.

### Train and evaluate a policy

After [installing SAGEflex](https://sageflex.readthedocs.io/en/latest/installation/), run this example in an
empty directory. The example creates the profiles and saves a configuration
for evaluation and checkpoint resume.

```python
import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, IPPO, training_updates=2, num_parallel_envs=4)
training = sageflex.train(config)
sageflex.evaluate(training.run_directory, data_path="three_sites/test")
```

### Verify your own data

Put training and validation profiles in `data/train/`. Put each evaluation
dataset in a sibling folder such as `data/winter/`. Verify all folders
with one command. The time step `dt` is in hours.

```shell
sageflex verify-data data --dt 0.25
```

[Prepare the CSV files](https://sageflex.readthedocs.io/en/latest/how-to/manage-data/) · [Data format](https://sageflex.readthedocs.io/en/latest/reference/data/)

### Start a research project

One command creates a blank project in `my-project/`.

```shell
sageflex init my-project
```

Put experiment settings in `conf/`, input profiles in `data/` and plotting
notebooks in `visualisation/`. Each training run saves its configuration
and checkpoints under `results/runs/`.

Each command below works independently.

| Command | What it does |
| --- | --- |
| `sageflex init --list-demos` | Lists available examples without creating any files. |
| `sageflex init my-study --demo ev_charging` | Creates the [EV charging project](https://sageflex.readthedocs.io/en/latest/tutorials/4_customisation/) in `my-study/`. |
| `sageflex init paper --demos` | Creates all six demonstration projects under `paper/`, each in its own directory. |

[Project structure](https://sageflex.readthedocs.io/en/latest/reference/cli/#project-structure) ·
[Reproduce the paper figures](demonstration_projects/PAPER.md)

## Policy visualisation

GradMAP dispatches batteries at ten sites on the IEEE 13-bus distribution
network. Node colours show the worst phase voltage. Line width shows
loading relative to the current rating.

![IEEE13 battery dispatch, node voltage range, peak line loading, tariff and mean battery SOC](docs/_static/gallery/ieee13.gif)

[HEMS](docs/_static/gallery/hems.gif) ·
[IEEE123](docs/_static/gallery/ieee123.gif) ·
[Transmission and distribution](docs/_static/gallery/transdistnet.gif) ·
[Gallery settings and interpretation](https://sageflex.readthedocs.io/en/latest/reproducibility/policy-gallery/) ·
[Render a dispatch GIF](https://sageflex.readthedocs.io/en/latest/evaluation/#animate-a-saved-policy)

The training tutorials and gallery use the same SAGEflex animation API.
For a compatible run, use

```python
import sageflex

animation = sageflex.animate_run("results/runs/<run>", save_path="dispatch.gif")
```

## Tutorials

1. [Plot and verify the default dataset and generate profiles with HEDGE](https://sageflex.readthedocs.io/en/latest/tutorials/1_dataset/).
2. [Train IPPO, MAPPO, QMIX or GradMAP](https://sageflex.readthedocs.io/en/latest/tutorials/#train-a-policy) and [compare parameter sharing strategies](https://sageflex.readthedocs.io/en/latest/tutorials/2_09_training_distnet_mappo_heterogeneous/).
3. [Tune MAPPO's learning rate, minibatch size and entropy coefficient](https://sageflex.readthedocs.io/en/latest/tutorials/3_tuning_distnet_mappo/).
4. [Build an EV charging experiment with MADDPG](https://sageflex.readthedocs.io/en/latest/tutorials/4_customisation/) in the [EV charging project](demonstration_projects/ev_charging/README.md).
5. [Batch power flows and gradients for distribution and transmission grids](https://sageflex.readthedocs.io/en/latest/tutorials/5_standalone_power_flow/).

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

See the [developer guide](https://sageflex.readthedocs.io/en/latest/contributing/) for tests, documentation
builds and contribution guidelines.

## Licence

SAGEflex is licensed under the [Apache License 2.0](LICENSE), which permits
both commercial and non-commercial use of the software.

For datasets, users are responsible for verifying that their
intended use, including commercial use, complies with the applicable terms
and for obtaining any necessary permissions.
See [Data Licences and Attribution](src/sageflex/examples/datasets/realistic_default/DATA_LICENSES.md)
for details.
