# Tutorials

Start with devices and environments, then choose a training or extension
tutorial. Notebooks include saved output; Markdown tutorials provide commands
and example files.

## Choose a path

| Tutorial | Concrete result | Prerequisite |
| --- | --- | --- |
| 1 | Trace devices → meters → network → RL signals | none |
| 2 | Step one complete HEMS episode | Tutorial 1 |
| 3 | Inspect a three-phase feeder rollout and animation | Tutorial 2 |
| 4 | Train, select, evaluate, and plot IPPO, MAPPO and QMIX policies | Tutorial 2 |
| 5 | Convert a raw time series into a verified package | Tutorial 2 |
| 6 | Run a readable project-local environment subclass | Tutorials 1–2 |
| 7 | Differentiate HEMS reward and margins directly | Tutorial 2 |
| 8 | Compare candidates without test leakage | Tutorial 4 |
| 9 | Replace the electrical network block | Tutorial 3 |
| 10 | Download and run a project-local MADDPG algorithm | Tutorial 4 |
| 11 | Convert HEDGE profiles, train, and inspect held-out dispatch | Tutorial 5 |
| 12 | Batch heterogeneous agents and configure partial parameter sharing | Tutorial 4 |
| 13 | Solve standalone power flows and compare CPU/GPU timings | none |

New readers should follow 1–3 in order, then choose the row matching their
research task. The tutorial track assumes a Linux CUDA GPU is available;
Tutorial 4's retained output uses its full 1000-update GPU configuration. The
separate {doc}`../quickstart` is the cross-platform CPU installation check.
`SAGEFLEX_TUTORIAL_MODE=ci` shortens expensive examples for automated CPU
execution. It checks that the code runs; it does not establish policy convergence.

## Key features

| Feature | Run this example |
| --- | --- |
| JAX-native environment stepping and rollout | Tutorials 2 and 3 |
| Different observation/action dimensions, no universal padding | Tutorial 12 |
| Independent and partially shared policy parameters | Tutorial 12 |
| Gradients through device physics and power flow | Tutorials 7 and 13 |
| Validation-based hyperparameter selection | Tutorial 8 |
| Own profiles or HEDGE-generated profiles | Tutorials 5 and 11 |
| Project-local environment, network or algorithm | Tutorials 6, 9 and 10 |

For callable signatures, use {doc}`../reference/index`. For the supported
learning methods and physical models, use {doc}`../reference/algorithms` and
{doc}`../reference/environments`.

```{toctree}
:maxdepth: 1

01_env_blocks_tutorial
02_hems_tutorial
03_distnet_tutorial
04_training_tutorial_1
05_training_tutorial_2
06_training_tutorial_3
06_dataset_authoring
07_differentiable_hems
08_validation_sweep
09_custom_network_block
10_custom_algorithm
11_hedge_profile_generation
12_heterogeneous_agents
13_standalone_power_flow
```

## Short recipes

```{toctree}
:maxdepth: 1

../how-to/configure-experiment
../how-to/manage-data
../how-to/lifecycle
../how-to/solve-power-flow
../how-to/add-device
../how-to/add-environment
../how-to/add-network
../how-to/add-algorithm
../how-to/validate-extension
../how-to/add-benchmark
```
