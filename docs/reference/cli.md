# Command-line interface

All commands below are implemented by the installed `sageflex` executable.
Run `uv run sageflex COMMAND --help` for the parser's current syntax.

## Data

```text
sageflex init-data [--config CONFIG]
sageflex verify-data PATH [--config CONFIG]
```

`init-data` is interactive. With `--config`, the environment's agent, device,
and network profile schemas define the questions and the config's `data_path`
fixes the destination below repository `data/`. Without a config, the terminal
asks for the destination and intended schemas. `verify-data` validates the
package and writes its content-bound certificate; `--config` is required when
the package uses project-local schemas.

## Train and resume

```text
sageflex train CONFIG [--resume RUN_DIR] [--resume-option FIELD=JSON ...]
```

`CONFIG` is a Python file defining `config`. A fresh run creates an
authoritative run directory. `--resume` continues the checkpoint in the named
directory only after source, configuration, dataset, and artifact identities
match. It is not a warm start from an arbitrary policy.

Keep `CONFIG` unchanged when resuming. Use repeatable `--resume-option` flags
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
sageflex sweep SPEC [--output SWEEP_DIR] [--no-final-evaluation]
sageflex sync RUN_OR_SWEEP_DIR --wandb
```

`SPEC` defines one `SweepSpec` named `sweep`. Reuse the same output directory
to resume. Test evaluation happens only after validation selection unless
`--no-final-evaluation` is supplied. W&B is an optional mirror; `sync` uploads
pending offline records and never replaces local artifacts as authority.

## Exit and error behaviour

Malformed configs, unverified data, incompatible artifacts, unsupported action
spaces, and unsafe numerical domains fail before the compiled hot path with an
actionable exception. Interactive data commands render a visible success or
failure status; non-interactive commands return a non-zero exit status on
failure.
