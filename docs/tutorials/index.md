# Tutorials

From the root of a SAGEflex checkout, start JupyterLab:

```shell
uv run --with jupyterlab jupyter lab
```

For a CUDA 12 installation, add `--extra cuda12` after `uv run`. See the [installation guide](../installation.md) for other backends. Open `docs/tutorials/` and use the Python kernel from this environment. Run the cells in order. Each notebook includes saved results.

## 1. Prepare data

[Plot and verify the default data and HEDGE profiles](1_dataset.ipynb).
Create a package with `sageflex.init_data()`. Inspect the time axis, units and source IDs. Read the report from `sageflex.verify_data()`. Convert a household profile from interval energy to power and check it against the source.

## 2. Train a policy

Select an environment and a learner. Each notebook prepares its data, trains a policy, selects a checkpoint on validation days and evaluates it on test days. The final cells plot the learning curves and dispatch, then replay one day as an animation.

| Environment | IPPO | MAPPO | QMIX | GradMAP |
| --- | --- | --- | --- | --- |
| HEMS | [IPPO](2_01_training_hems_ippo.ipynb) | [MAPPO](2_02_training_hems_mappo.ipynb) | [QMIX](2_03_training_hems_qmix.ipynb) | [GradMAP](2_04_training_hems_gradmap.ipynb) |
| DistNetEnv | [IPPO](2_05_training_distnet_ippo.ipynb) | [MAPPO](2_06_training_distnet_mappo.ipynb) | [QMIX](2_07_training_distnet_qmix.ipynb) | [GradMAP](2_08_training_distnet_gradmap.ipynb) |
| TransDistNetEnv | [IPPO](2_10_training_transdistnet_ippo.ipynb) | [MAPPO](2_11_training_transdistnet_mappo.ipynb) | [QMIX](2_12_training_transdistnet_qmix.ipynb) | [GradMAP](2_13_training_transdistnet_gradmap.ipynb) |

Start with **HEMS** to see how the sites share one import and export limit. In **DistNetEnv**, compare the voltages upstream and downstream. In **TransDistNetEnv**, trace each feeder to the common transmission grid and check the current on line 21 to 22.

Each notebook trains a second policy without the selected grid penalty. Both policies see the same physical network. Compare the number of hours outside the limit over three test days. Then check how each battery responds on the first day.

GradMAP uses the settings from Figure 4 of the SAGEflex paper in `conf/tutorials/figure4.py`. The other learners use the same sites, profiles and sampling budget. QMIX uses nine discrete actions.

A full run uses 500 parallel environments and 300 updates. Each episode covers 24 hours. The examples use six days for training, three for validation and three for testing. They illustrate a daily pattern, not seasonal variation. For a small installation check, use the [CPU quickstart](../quickstart.md).

[Compare three MAPPO policies on the same feeder](2_09_training_distnet_mappo_heterogeneous.ipynb). First, give each site one battery. Then split the battery at site C into two smaller batteries. Keep the total power and capacity fixed. Finally, let sites A and B share weights. Check which agents can run together and which ones use the same parameters.

To supply your own actions without training, step through [HEMS](../how-to/step-hems.ipynb) or [DistNetEnv](../how-to/step-distnet.ipynb).

## 3. Tune hyperparameters

[Set up a MAPPO sweep on the feeder](3_tuning_distnet_mappo.ipynb).
Edit the learning rates and batch sizes in one cell. Compare all four combinations at a fixed number of samples per update.

## 4. Build your own project

[Train two charging sites](4_customisation.ipynb).
Open `project_demo/` at the repository root. It contains a dataset, a charger, a subclass of `DistNetEnv` and a local MADDPG implementation. Edit the arrival time, departure time and charge requirements in `ev_scenarios.csv`. Tune the MADDPG actor and critic learning rates. Compare charging times and departure charge with and without a penalty for exceeding the shared import limit.

## 5. Solve power flow

[Compute power flows and sensitivities](5_standalone_power_flow.ipynb).
Choose a network from the list. Set active and reactive power in physical units or scale the original values. Check convergence and power direction on IEEE13 and case14. Read the sensitivities and the printed JAX native times for the forward and reverse passes.

```{toctree}
:hidden:
:maxdepth: 1

1_dataset
2_01_training_hems_ippo
2_02_training_hems_mappo
2_03_training_hems_qmix
2_04_training_hems_gradmap
2_05_training_distnet_ippo
2_06_training_distnet_mappo
2_07_training_distnet_qmix
2_08_training_distnet_gradmap
2_09_training_distnet_mappo_heterogeneous
2_10_training_transdistnet_ippo
2_11_training_transdistnet_mappo
2_12_training_transdistnet_qmix
2_13_training_transdistnet_gradmap
3_tuning_distnet_mappo
4_customisation
5_standalone_power_flow
```

## Reference examples

```{toctree}
:maxdepth: 1

../how-to/device-meter-network
../how-to/step-hems
../how-to/step-distnet
../how-to/differentiate-hems
../how-to/heterogeneous-agents
../how-to/convert-time-series
../how-to/train-with-hedge
../how-to/dataset-authoring
../how-to/ippo-validation-sweep
../how-to/custom-hems
../how-to/replace-network
../how-to/maddpg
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
