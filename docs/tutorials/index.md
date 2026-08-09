# Tutorials

SAGEflex models a simple story: homes contain devices, devices create power at
their meters, a network carries that power, and an environment decides what an
agent observes and is rewarded for. You do not need to understand JAX or power
flow before starting.

## Choose a path

If this is your first visit, read Tutorials 1–3 in order:

1. **Tutorial 1** explains the pieces and the direction in which information
   moves.
2. **Tutorial 2** runs one complete home-energy environment.
3. **Tutorial 3** replaces the simple network with a detailed distribution
   feeder.

After that, choose the path that matches your goal:

| I want to… | Read |
| --- | --- |
| train, resume, evaluate, and reproduce one run | Tutorial 4 |
| use my own CSV time series | **Tutorial 5: Bring Your Own Data** and the [Dataset Authoring Guide](06_dataset_authoring.md) |
| change devices, observations, rewards, constraints, or transitions | Tutorial 6 |
| differentiate through a certified HEMS rollout | Tutorial 7 |
| compare policies without looking at test data too early | Tutorial 8 |
| replace the electrical network model | Tutorial 9 |
| write and run a project-local MADDPG algorithm | Tutorial 10 |

## Tutorial map

| Tutorial | Main idea | Suggested prerequisite |
| --- | --- | --- |
| 1 | Devices, meters, network blocks, and environment rules | none |
| 2 | The HEMS reset/step loop | Tutorial 1 |
| 3 | A detailed distribution feeder | Tutorial 2 |
| 4 | Train, resume, evaluate, and reproduce | Tutorial 2 |
| 5 | Bring your own CSV profiles: manifest, mapping, and compact batches | Tutorial 2 |
| 6 | Direct environment customization with a small subclass | Tutorials 1–2 |
| 7 | Reward and constraint gradients | Tutorial 2 |
| 8 | Validation-based model selection | Tutorial 4 |
| 9 | A custom network block | Tutorial 3 |
| 10 | A project-local MADDPG algorithm | Tutorial 4 |

The examples run on CPU unless a tutorial says otherwise. Tutorials that offer
`SAGEFLEX_TUTORIAL_MODE=ci` use it only to shorten execution; CI success proves
that the code path runs, not that a learning algorithm has converged.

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
```
