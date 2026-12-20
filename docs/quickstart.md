# CPU quickstart

Train an IPPO policy for three sites that share a grid connection. The example
uses the same profiles, devices and hourly time steps as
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

`three_site_dispatch` prepares the profiles in `data/three_sites/` and returns
the training configuration. The trainer selects a policy using validation
days. Evaluation then runs that policy on held-out test days. The plot shows
the first test day for seed 1001.

The script prints the run directory under `results/runs/`, the mean test cost
and the path to the dispatch plot.

## What the run directory contains

| Artifact | Purpose |
| --- | --- |
| `config.py`, `resolved_config.json` | reconstructable source config and resolved intent |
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
