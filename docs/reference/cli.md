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
Place `sageflex-inputs-1.0.0.zip` in your working directory to include the
three verified paper datasets. Without those inputs the corresponding
projects can still redraw the anchor measurements.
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
sageflex init-data [--config CONFIG]
sageflex verify-data PATH [--config CONFIG]
```

`init-data` is interactive. With `--config`, the environment's agent, device,
and network profile schemas define the questions and the config's `data_path`
fixes the destination below project `data/`. Without a config, the terminal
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
  [--max-episodes N] [--data-path PATH] [--stochastic]
```

The default is deterministic action selection with independent episode resets.
`chronological_carry` is only for state-carry experiments whose time-series
contract permits it. `--data-path` relocates the recorded dataset; it does not
replace its verified content identity. `--max-episodes` must be positive.

## Plot a dispatch

```text
sageflex plot-dispatch RUN_DIR \
  [--seed SEED] [--episode INDEX] [--output FILE] [--data-path PATH] \
  [--agents NAME [NAME ...]]
```

This replays one episode bound to the latest compatible independent test
evaluation, verifies the selected policy and report, and writes a PNG. It does
not select a new policy or open a new test split. `--agents` filters individual
panels, not system totals. Groups above eight traces use population summaries.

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

Malformed configs, unverified data, incompatible artifacts, unsupported action
spaces, and unsafe numerical domains fail before the compiled hot path with an
actionable exception. Interactive data commands render a visible success or
failure status; non-interactive commands return a non-zero exit status on
failure.
