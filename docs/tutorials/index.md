# Tutorials

Start with a dataset, train a controller or go straight to
[standalone power flow](5_standalone_power_flow.ipynb).
Each notebook includes saved output. To run one yourself, start
JupyterLab from the repository root:

```shell
uv run --extra power-flow --with jupyterlab jupyter lab
```

Include the [extra for your JAX backend](../installation.md#choose-a-backend)
if you use an accelerator. Open `docs/tutorials/`, select the kernel from
the project environment and run the cells in order.

## 1. Prepare data

[Plot and verify the default data and HEDGE profiles](1_dataset.ipynb).
Create a package with `sageflex.init_data()`. Inspect the time axis, units and source IDs. Read the report from `sageflex.verify_data()`. Convert a household profile from interval energy to power and check it against the source.

## 2. Train a policy

Select an environment and a learner. Each notebook prepares its data, trains a policy, selects a checkpoint on validation days and evaluates it on test days. The final cells plot the learning curves and dispatch, then replay one day as an animation.

The saved GIFs use the first test day with a nominal reset. Each frame shows
one hour. Compare the tariff with mean battery SOC and either total PCC
power at home or the node voltage range and peak line loading on the
network. Coupled networks report Tx and Dx separately.

The final cell calls [sageflex.animate_run](../evaluation.md#animate-a-saved-policy).
It selects panels from the network and installed devices. Matplotlib and
Pillow render the GIF directly.
Viewing the saved outputs requires no installation.

| Environment | IPPO | MAPPO | QMIX | GradMAP |
| --- | --- | --- | --- | --- |
| HEMS | [IPPO](2_01_training_hems_ippo.ipynb) | [MAPPO](2_02_training_hems_mappo.ipynb) | [QMIX](2_03_training_hems_qmix.ipynb) | [GradMAP](2_04_training_hems_gradmap.ipynb) |
| DistNetEnv | [IPPO](2_05_training_distnet_ippo.ipynb) | [MAPPO](2_06_training_distnet_mappo.ipynb) | [QMIX](2_07_training_distnet_qmix.ipynb) | [GradMAP](2_08_training_distnet_gradmap.ipynb) |
| TransDistNetEnv | [IPPO](2_10_training_transdistnet_ippo.ipynb) | [MAPPO](2_11_training_transdistnet_mappo.ipynb) | [QMIX](2_12_training_transdistnet_qmix.ipynb) | [GradMAP](2_13_training_transdistnet_gradmap.ipynb) |

Compare two policies on the same physical network. Only one has a penalty
for the selected grid limit. In HEMS, look at the shared import and export
limit. In DistNetEnv, compare upstream and downstream voltages. In
TransDistNetEnv, follow the line current as power flows between networks.

The GradMAP settings come from `conf/tutorials/figure4.py`. The other
learners use the same sites, profiles and sampling budget. These short
series illustrate a daily pattern, not seasonal variation.
For a smaller run, use the [CPU quickstart](../quickstart.md).

[Compare three MAPPO policies on the same distribution network](2_09_training_distnet_mappo_heterogeneous.ipynb). First, give each site one battery. Then split the battery at site C into two smaller batteries. Keep the total power and capacity fixed. Finally, let sites A and B share weights. Check which agents can run together and which ones use the same parameters.

For a short example without training, [watch six hours of random actions](../_static/tutorials/distnet-rollout.gif)
on IEEE13. Run `uv run python -m docs.examples.distnet_rollout` from the
repository root to generate it with `animate_rollout`.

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

Dataset <1_dataset>
HEMS · IPPO <2_01_training_hems_ippo>
HEMS · MAPPO <2_02_training_hems_mappo>
HEMS · QMIX <2_03_training_hems_qmix>
HEMS · GradMAP <2_04_training_hems_gradmap>
DistNet · IPPO <2_05_training_distnet_ippo>
DistNet · MAPPO <2_06_training_distnet_mappo>
DistNet · QMIX <2_07_training_distnet_qmix>
DistNet · GradMAP <2_08_training_distnet_gradmap>
DistNet · Parameter sharing <2_09_training_distnet_mappo_heterogeneous>
TransDistNet · IPPO <2_10_training_transdistnet_ippo>
TransDistNet · MAPPO <2_11_training_transdistnet_mappo>
TransDistNet · QMIX <2_12_training_transdistnet_qmix>
TransDistNet · GradMAP <2_13_training_transdistnet_gradmap>
Tune MAPPO <3_tuning_distnet_mappo>
Build a project <4_customisation>
Standalone power flow <5_standalone_power_flow>
```
