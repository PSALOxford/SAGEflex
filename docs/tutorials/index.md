# Tutorials

Choose **Open in Colab** to run a notebook in your browser. The first
code cell uses the CPU installation command by default.

To use a GPU or TPU, select **Runtime → Change runtime type** in Colab.
In the [installation guide](../installation.md#choose-a-backend), choose the
same backend, **Linux**, **x86-64** and **pip**. Replace the command after
`!` in the first code cell, then select **Run all**.

To check which device JAX uses, run `import jax` and `jax.devices()` after setup.

To run locally, [install SAGEflex](../installation.md#choose-a-backend)
and Jupyter. Download a notebook or get all 16 in one ZIP. Start in an
empty folder with a fresh kernel. Each notebook includes the results of
a full run.

Tutorial 1 includes setup instructions for [HEDGE](https://github.com/floracharbo/hedge).
For a project with custom Python modules, follow the [EV charging guide](4_customisation.md).

## 1. Prepare data

[Plot and verify the default dataset](1_dataset.ipynb). Then
[generate household profiles with HEDGE](1_dataset.ipynb#generate-household-profiles-with-hedge)
and use them in SAGEflex.

## 2. Train a policy

Select an environment and a learner from the table. Each of these twelve
notebooks prepares its data, trains a policy, selects a checkpoint on
validation days and evaluates it on test days. The final cells plot the
learning curves and dispatch, then replay one day as an animation.

The saved GIFs use the first test day with a nominal reset. Each frame shows
one hour. Compare the tariff with mean battery SOC and either total PCC
power in HEMS or the node voltage range and peak line loading on the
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

The training notebooks use `sageflex.examples.three_site_dispatch` to
prepare three sites and twelve synthetic days of demand, solar and price profiles.
For a smaller run, use the [CPU quickstart](../quickstart.md).

For a short example without training, [watch six hours of random actions](../_static/tutorials/distnet-rollout.gif)
on IEEE13. Download {download}`distnet_rollout.py <../examples/distnet_rollout.py>`
and run `python distnet_rollout.py` to generate the animation in `results/`.

### 2.09 · Batching and parameter sharing

[Train MAPPO with different observation and action dimensions](2_09_training_distnet_mappo_heterogeneous.ipynb).
A and B each control one battery. C controls two. Batch A and B with
independent parameters, then let them share weights. Compare parameter
counts, training times, validation returns and test performance on the
same four batteries.

## 3. Tune hyperparameters

[Tune MAPPO on the IEEE 13-bus distribution network](3_tuning_distnet_mappo.ipynb).
Compare 18 combinations of learning rate, minibatch size and entropy
coefficient. One sweep selects the settings on validation days and
evaluates the final policy on test days.

## 4. Build your own project

[Customise an EV charging project](4_customisation.md).
Edit the charger, environment and MADDPG learner. Compare import violations
and departure charge under a shared 15 kW limit.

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
