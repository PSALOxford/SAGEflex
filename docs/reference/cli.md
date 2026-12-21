# Command-line interface

All commands below are implemented by the installed `sageflex` executable.
Run `uv run sageflex COMMAND --help` for the parser's current syntax.

## Research projects

```shell
sageflex init my-project
sageflex init --list-demos
sageflex init my-ev-study --demo ev_charging
sageflex init paper --demos
```

Choose a new or empty directory. The first command creates a blank research
project. Use `--demo` to start with a specific example, or `--demos` to put
all available projects in separate directories under the destination.
The [training notebooks](../tutorials/index.md) run directly with the
installed library and prepare their own three-site profiles.

From a checkout, `sageflex init` uses the local demonstration sources.
You can redraw the anchor measurements without downloading training inputs.
For new measurements, download the dataset in each project that needs one.
If you already have `sageflex-inputs-1.0.0.zip`, place it in the working
directory or the archive directory before initialising the projects.
See the {download}`paper guide <../../demonstration_projects/PAPER.md>`.

An installed wheel reads versioned ZIPs and matching `.sha256` files from
the directory named by `SAGEFLEX_RESOURCES`. Set it before using an
unpublished release. Without a local directory the wheel requests the assets
from the matching GitHub release. Each ZIP contains one project.

Keep `.sageflex/` with each project while the library is a local dependency.
Run `uv sync --locked` in the individual project directory.
Use a separate virtual environment for each project.

The nearest `[tool.sageflex]` project owns the configuration, data and
outputs. Put experiment settings in `conf/` and sweep specifications in
`conf/sweeps/`. Keep custom Python packages in `algorithms/`, `devices/`,
`envs/` and `networks/` with their `__init__.py` files. Entry points live in
`scripts/` and plotting notebooks in `visualisation/`.

Use the same Python imports throughout the project. For example, import
`envs/charging_env.py` with `from envs.charging_env import ChargingEnv`.
SAGEflex adds the project root to the import path when it loads a config
or sweep. Each run saves a `config.py` that imports from this same project.

New training and sweep records go to `results/runs/`. Use `results/figures/`
and `results/tables/` for exports and `results/anchor/` for reference results.

## Data

```text
sageflex download clnr-data
sageflex download distnet
sageflex download policy_gallery
sageflex download cs4_ieee8500_single_device_20261116
sageflex init-data [--config CONFIG]
sageflex verify-data PATH [--config CONFIG]
```

Run `sageflex download DATASET` from within the project that will use it.
It reads `sageflex-profiles-DATASET-<version>.zip` and its SHA-256 sidecar
from `SAGEFLEX_RESOURCES` or the matching release. It installs the profiles
in `data/DATASET/` and leaves an existing directory unchanged.

| Dataset | Use |
| --- | --- |
| `clnr-data` | [2,116 observed household demand profiles](data.md#extended-household-demand) |
| `distnet` | CS1 compilation experiments |
| `policy_gallery` | CS3 training and evaluation |
| `cs4_ieee8500_single_device_20261116` | CS4 training and evaluation with the resampled population |

`init-data` is interactive. With `--config`, the environment's agent, device,
and network profile schemas define the questions. A relative `data_path`
selects a folder under the project's `data/` directory. An absolute path
selects that location directly. Without a config, the terminal
asks for the destination and intended schemas. `verify-data` validates the
package and writes its content-bound certificate; `--config` is required when
the package uses project-local schemas.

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
sageflex evaluate RUN_DIR \
  [--seeds SEED [SEED ...]] \
  [--mode {independent,chronological_carry}] \
  [--max-episodes N] [--data-path PATH] [--stochastic] [--strict-source]
```

The default is deterministic action selection with independent episode resets.
`chronological_carry` is only for state-carry experiments whose time-series
contract permits it. `--data-path` relocates the recorded dataset; it does not
replace its verified content identity. `--max-episodes` must be positive.
Use `--strict-source` to require identical package contents. By default,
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
sageflex sweep SPEC [--name NAME] [--no-final-evaluation]
```

`SPEC` defines one `SweepSpec` named `sweep`. Use `--name experiment_1` to write
`results/runs/experiment_1/` in the project that owns the sweep. The name
must be a single directory name. Omit it to generate a timestamped name.
Each sweep needs a new directory. Test evaluation happens only after validation selection unless
`--no-final-evaluation` is supplied. W&B is an optional mirror. Use W&B's own
tools to upload offline files; local artifacts remain authoritative.

## Exit and error behaviour

Python, JAX and the configured libraries report errors as they occur.
SAGEflex checks scientific compatibility when loading data, policies and
checkpoints. Interactive data commands render a visible success or
failure status; non-interactive commands return a non-zero exit status on
failure.
