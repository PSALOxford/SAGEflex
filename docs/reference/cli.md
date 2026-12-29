# Command-line interface

Run `sageflex COMMAND --help` for the options available to each command.

## Research projects

Choose one command below. To create a project, specify a new or empty
directory. The Python equivalent is {py:func}`sageflex.init_project`.

### Create a blank project

```shell
sageflex init my-project
```

This creates the [project structure](#project-structure) in `my-project/`.
Start with a configuration in `conf/` and your input profiles in `data/`.

### List the available examples

```shell
sageflex init --list-demos
```

This prints the names you can pass to `--demo`. It creates no files.

### Start from one example

```shell
sageflex init my-study --demo ev_charging
```

This creates an editable [EV charging project](../tutorials/4_customisation.md)
in `my-study/`. Change the charger model in `devices/charger.py` or compare
the configurations in `conf/mappo.py` and `conf/maddpg.py`.

### Get all demonstration projects

```shell
sageflex init paper --demos
```

The `paper/` directory contains six independent projects. The EV charging
tutorial uses `ev_charging/`. The five paper projects are `environment_coupling/`
and `case_study_1/` through `case_study_4/`.

To reproduce a paper figure, open the project's `visualisation/plot.ipynb`
and select **Run All**. The measurements are included. For new experiments,
see the {download}`paper guide <../../demonstration_projects/PAPER.md>` for
datasets and hardware.

A source checkout supplies the examples locally. An installed wheel
downloads them from the matching GitHub release. The standalone
[tutorial notebooks](../tutorials/index.md) run without `sageflex init`.

### Project structure

Blank projects and examples share the same layout. A blank project starts
with empty input and result directories. The tree omits Python package
markers (`__init__.py`).

```text
my-project/
├── README.md
├── pyproject.toml      Project settings and dependencies
├── uv.lock             Exact dependency versions
├── .gitignore
├── .sageflex/          Local copy of the library
├── conf/               Experiment configurations
│   └── sweeps/         Hyperparameter searches
├── data/               Input profiles and verification records
├── algorithms/         Custom learning algorithms
├── devices/            Custom physical device models
├── envs/               Custom environments
├── networks/           Custom network models
├── scripts/            Data preparation and experiment scripts
├── visualisation/      Plotting code and notebooks
└── results/
    ├── runs/           Training, evaluation and sweep records
    ├── figures/        Plots and animations
    ├── tables/         Exported tables
    └── anchor/         Reference measurements for comparison
```

Run `uv sync --locked` inside the individual project directory to create
its own environment. Keep `.sageflex/` with the project when copying it.

SAGEflex finds the project root by looking for the nearest `pyproject.toml`
with a `[tool.sageflex]` section. Configurations and sweeps import from
that root, so both can use `from envs.charging_env import ChargingEnv`
in the EV example.

Each training run saves its own `config.py` in `results/runs/`. You can
edit the next experiment in `conf/` and still inspect the settings used
for an earlier run. Keeping reference measurements in `results/anchor/`
lets you compare new results with the paper.

(cli-datasets)=
## Data

In Python, use {py:func}`sageflex.download_dataset` to install an optional dataset.

```text
sageflex download clnr-data
sageflex download distnet
sageflex download policy_gallery
sageflex download cs4_ieee8500_single_device_20261116
sageflex verify-data [ROOT] [--config CONFIG] [--dt HOURS] [--independent-segment-hours HOURS]
```

Run `sageflex download DATASET` from within the project that will use it.
The command verifies the download and installs the profiles in
`data/DATASET/`. It leaves an existing dataset directory unchanged.

| Dataset | Use |
| --- | --- |
| `clnr-data` | [2,116 observed household demand profiles](data.md#extended-household-demand) |
| `distnet` | CS1 compilation experiments |
| `policy_gallery` | CS3 training and evaluation |
| `cs4_ieee8500_single_device_20261116` | CS4 training and evaluation with the resampled population |

`verify-data` checks `train/` and all sibling evaluation folders under
`ROOT` (default `data/`). Only `train/` is required. For 15-minute samples
in independent daily blocks, run

```shell
sageflex verify-data data --dt 0.25 --independent-segment-hours 24
```

Pass `--config conf/maddpg.py` to use the configuration's `dt` and custom
schemas. Existing manifests record the time step. Each folder gets its own
`verification.json`. See [Prepare datasets](../how-to/manage-data.md).

## Train and resume

```text
sageflex train CONFIG
sageflex train --resume RUN_DIR [--resume-option FIELD=JSON ...]
```

`CONFIG` is a Python file defining `config`. A fresh run creates an
authoritative run directory. `--resume` continues the checkpoint in the named
directory only after source, configuration, dataset, and artifact identities
match. It is not a warm start from an arbitrary policy.

Use `sageflex train results/runs/<run>/config.py` to start a fresh run with
the recorded settings. Resume loads that file and the checkpoint. Both
commands require the project modules imported by the configuration.
Use repeatable `--resume-option` flags
for operational changes, such as `--resume-option log_each_update=true`.
Scientific configuration cannot be overridden. See
[resume options](checkpoints.md#resume) for allowed fields and JSON values.

## Evaluate

```text
sageflex evaluate RUN_DIR --data-path PATH \
  [--seeds SEED [SEED ...]] \
  [--mode {independent,chronological_carry}] \
  [--max-episodes N] [--stochastic] [--strict-source]
```

The default is deterministic action selection with independent episode resets.
`chronological_carry` is only for state-carry experiments whose time-series
contract permits it. `--data-path` selects a verified dataset.
Use a name relative to `data/` or an absolute path. The evaluator uses the
normalization saved during training. `--max-episodes` must be positive.
Use `--strict-source` to require identical SAGEflex source code. By default,
a package-only change produces a warning if the selected implementations
and scientific inputs match. See [source compatibility](compatibility.md).

## Plot a dispatch

```text
sageflex plot-dispatch RUN_DIR \
  [--seed SEED] [--episode INDEX] [--output FILE] [--data-path PATH] \
  [--agents NAME [NAME ...]]
```

This replays one episode bound to the latest compatible independent test
evaluation, verifies the selected policy and report, and writes a PNG.
Choose a seed and an episode included in that evaluation. `--agents` filters
individual panels and leaves system totals unchanged. Groups above eight
traces use population summaries.

## Sweep and tracking

```text
sageflex sweep SPEC [--name NAME] (--test-data-path PATH | --no-final-evaluation)
```

`SPEC` defines one `SweepSpec` named `sweep`. Use `--name experiment_1` to write
`results/runs/experiment_1/` in the project that owns the sweep. The name
must be a single directory name. Omit it to generate a timestamped name.
Each sweep needs a new directory.

Training and validation use the base configuration's `data_path`.
`--test-data-path` supplies the test dataset for final evaluation only.
Use `--no-final-evaluation` to stop after validation selects a candidate.

W&B is an optional mirror. Use W&B's own
tools to upload offline files; local artifacts remain authoritative.

## Exit and error behaviour

Python, JAX and the configured libraries report errors as they occur.
SAGEflex checks scientific compatibility when loading data, policies and
checkpoints. Interactive data commands render a visible success or
failure status; non-interactive commands return a non-zero exit status on
failure.
