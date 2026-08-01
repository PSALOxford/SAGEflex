# Tutorials

The tutorials are ordered from equations and environment loops to complete,
reproducible experiments. Tutorial 4 is the first run-directory workflow: it
trains a small policy, demonstrates exact resume, evaluates from the run
bundle, and plots the common metrics file.

If you are preparing your own dataset, start with [Dataset Authoring Guide](06_dataset_authoring.md).

| Tutorial | Main customization | Prerequisite | Default hardware | Reduced CI proves |
| --- | --- | --- | --- | --- |
| 1 | Device equations and blocks | none | CPU | reset/step equations execute |
| 2 | HEMS environment loop | Tutorial 1 | CPU | typed multi-agent loop executes |
| 3 | Distribution-network backend | Tutorial 2 | CPU | network backend contract executes |
| 4 | Config, train, resume, evaluate, reproduce | Tutorial 2 | CPU | run-bundle lifecycle executes |
| 5 | Manifest data, schema, Grain batches | Tutorial 4 | CPU | strict data-to-update path executes |
| 6 | Parameters, new device, task logic, full step | Tutorials 1–5 | GPU for full convergence | all four extension levels execute |
| 7 | Reward and raw-margin differentiation | Tutorial 2 | GPU recommended | real certified gradients execute |
| 8 | Validation-selected local sweep | Tutorial 4 | CPU | selection, final fit, and test execute |
| 9 | Custom network backend | Tutorial 3 | CPU | custom physics, a real IPPO update, and rollout execute |
| 10 | Custom algorithm boundary | Tutorial 5 | CPU | custom learner, policy, updates, and visualization execute |

Tutorial 6 defaults to the verified 500-update GPU budget. Tutorials 6–10
accept only `SAGEFLEX_TUTORIAL_MODE=full` or `ci`; CI selects `ci` explicitly,
while normal notebook execution remains the full research demonstration.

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
09_custom_network_backend
10_custom_algorithm
```
