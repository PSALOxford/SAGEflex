# CPU quickstart

Train an IPPO policy for three sites that share a grid connection. The example
uses the same profiles and hourly time steps as
[Tutorial 2.01](tutorials/2_01_training_hems_ippo.ipynb). Two updates with four
parallel environments are enough to check the installation. Use the full
tutorial to study policy performance.

## Train, evaluate and plot

[Install SAGEflex](installation.md) with the CPU option. In an empty folder,
run the code below or download {download}`quickstart.py` and run
`python quickstart.py`. The installed package includes the example data.

:::{literalinclude} quickstart.py
:language: python
:start-at: import sageflex
:::

`three_site_dispatch` returns an editable configuration. It prepares nine days in
`data/three_sites/train/` and three in `data/three_sites/test/`. Here the first site has a 2,000 kWh battery.
Change the learning rate or the device ratings and call `train` again to run
another experiment. Each run keeps its own settings. You can do this in a
notebook without creating a Python file.

The trainer selects a policy using validation
days. Evaluation then runs that policy on held-out test days. The plot shows
the first test day for seed 1001.

The script prints the run directory under `results/runs/`, the mean test cost
and the path to the dispatch plot.

To replay the same day as a GIF, add these lines to the script or run them
in the next notebook cell.

```python
animation = sageflex.animate_run(
    training.run_directory, save_path="dispatch.gif", evaluation_seed=1001,
)
```

## Start from a saved run

Each training run writes `config.py`, including the changes you made in
Python. To try a different learning rate, load the saved settings and edit
the new object. The first run stays available for comparison.

```python
config = sageflex.load_config(training.run_directory / "config.py")
config.learning_rate = 0.0005
second = sageflex.train(config)
```

To continue a run that has a [saved checkpoint](reference/checkpoints.md#resume),
use `sageflex.train(resume_from="results/runs/<run>")` with the original
run directory. This restores the learner state and random keys. If training
stopped before the first checkpoint, start a new run from the saved configuration.

## What the run directory contains

| Artifact | Purpose |
| --- | --- |
| `config.py` | Python configuration for reusing the exact training inputs |
| `resolved_config.json` | machine-readable settings and derived values for comparison |
| `source.json`, optional `source.patch` | package or Git source identity |
| `dataset.json` | portable dataset identity and chronological split membership |
| `metadata.json` | runtime versions, hardware, shapes, seeds, and timings |
| `checkpoints/` | resumable learner and optimizer state |
| `policies/`, `selection.json` | inference policies and the declared selection rule |
| `metrics.jsonl` | train, validation, and test metric records |
| `evaluations/`, `evaluation.json` | immutable protocol report and latest-report convenience copy |

For the schema and interruption behavior, see
{doc}`reference/run-artifacts`.

## Next steps

- [Run Tutorial 2.01](tutorials/2_01_training_hems_ippo.ipynb) to train for
  300 updates with 500 parallel environments and inspect the policy.
- [Configure an experiment](how-to/configure-experiment.md) to use your own
  devices and profiles.
- [Train and evaluate from the command line](how-to/lifecycle.md) in a
  research project.
