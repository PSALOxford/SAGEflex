# CPU quickstart

This quickstart verifies the complete local workflow: data setup, one small
IPPO training update, evaluation of the saved policy, and a physical dispatch
figure. It requires no external account and keeps optional W&B tracking off.

The smoke budget checks that the software works. It is deliberately too small
to support a claim about policy quality.

```{admonition} Real-world data is the default
:class: important
Choosing `no` when `init-data` asks about custom data creates a reusable package
from 20 CLNR residential-demand traces, Oxford solar and temperature series
from Renewables.ninja, and Octopus Agile price records. These sources come from
different calendar periods, so the library is a documented non-contemporaneous
composite, not a synchronized measurement campaign. See {doc}`reference/data`
for the exact dates, transformations, checksums, capacity limits, and
source-specific terms.
```

```{admonition} Want to see a trained policy?
:class: tip
This page intentionally stops at a CPU smoke run. Continue with
{doc}`tutorials/04_training_tutorial_1` for a three-home CUDA training run with
retained learning, validation, test, and dispatch output, or download its
compact {download}`quickstart.py` implementation.
```

## 1. Install

From a fresh clone, install the CPU environment:

```shell
uv sync --dev
```

See {doc}`installation` for CUDA 12 and TPU variants. Keep CPU selected for
this first run so its purpose is independent of accelerator availability.

## 2. Initialise and verify the profiles

The smoke config declares `data_path="hems"`, which resolves to the repository
directory `data/hems`. Create it with the bundled source profiles:

```shell
uv run sageflex init-data --config conf/hems/ippo_smoke_2node.py
```

Use these answers to create the canonical reusable HEMS package:

| Prompt | Answer | Meaning |
| --- | ---: | --- |
| Source episode hours | `24` | Keeps complete daily trajectories reusable by smoke and full experiments. |
| Resolution in minutes | `15` | Matches `dt=0.25` hours. |
| Chronological source episodes | `8` | Provides eight consecutive daily source trajectories. |
| Provide custom data? | `no` | Uses compatible bundled profiles and skips detailed source menus. |

`init-data` describes source trajectories, not the only horizon future configs
may use. The one-hour smoke config slices complete one-hour episodes from this
24-hour timeline; maintained 24-hour HEMS configs reuse the same package
without regenerating data. Chronological train/test membership is resolved for
the requesting config and samples inside every episode remain ordered.

Every prompt displays its valid options or an example answer. Then verify the
generated package against the same config:

```shell
uv run sageflex verify-data data/hems \
  --config conf/hems/ippo_smoke_2node.py
```

Successful verification ends with a visible `VERIFICATION PASSED` message and
writes `data/hems/verification.json`. If `data/hems` already exists, setup
refuses to overwrite it; verify the existing package instead.

## 3. Train the smoke policy

Force the CPU backend explicitly:

```shell
JAX_PLATFORMS=cpu uv run sageflex train \
  conf/hems/ippo_smoke_2node.py
```

The numerical values are stochastic outputs, so compare the structure rather
than expecting the exact numbers below:

```text
Episode data: Grain | cache=... | storage=memory | ...
JIT compilation: ...s
Initial policy | step=0 | episode_return_mean=... | cost=...
Training completed: 1/1 updates in ...s
Run bundle: runs/<timestamp>_ippo_HEMS
```

Copy the printed run directory. The first call includes profile-cache creation
and JAX compilation.

## 4. Evaluate the saved policy

Use the run directory, not a guessed checkpoint filename:

```shell
JAX_PLATFORMS=cpu uv run sageflex evaluate runs/<run-id> \
  --seeds 1001 --max-episodes 1
```

Expected structure:

```text
Evaluation | mode=independent | seeds=1 | episodes=1 | economic_cost_mean=...
Report: runs/<run-id>/evaluations/<evaluation-id>.json
```

Evaluation validates the saved source, config, dataset, environment, policy,
and normalization identities before applying the policy.

## 5. Plot physical dispatch

Plot the episode bound by the latest independent evaluation:

```shell
JAX_PLATFORMS=cpu uv run sageflex plot-dispatch runs/<run-id> \
  --seed 1001 --episode 0
```

The command reports the episode cost and writes a PNG inside the run directory.
The figure uses interval-aligned device power, passive demand and solar,
substation power, and end-of-interval physical state.

## What the run directory contains

The authoritative bundle includes:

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

The complete schema and interruption semantics are in
{doc}`reference/run-artifacts`.

## Measured example

The commands above were executed on 2026-08-10 with Python 3.12.12, JAX 0.9.2,
the CPU backend, and an AMD EPYC 7453 host. The first training process took
13.6 seconds wall time, including a 3.0-second JIT compilation and a new profile
cache. One-seed, one-episode evaluation took 11.5 seconds in a new process;
dispatch replay and PNG generation took 14.9 seconds in another new process.
These are orientation measurements, not performance claims: core count, cache
state, filesystem, and JAX version change them.

## Python workflow

After the same data package has been initialised and verified, the public
Python API runs the same implementation. This exact example is also available
as {download}`quickstart_api.py` and is executed in CI:

```python
import sageflex

config = sageflex.load_config("conf/hems/ippo_smoke_2node.py")
training = sageflex.train(config)
evaluation = sageflex.evaluate(
    training.run_directory,
    evaluation_seeds=(1001,),
    max_episodes=1,
)
figure_path = sageflex.plot_dispatch(
    training.run_directory,
    evaluation_seed=1001,
    episode_index=0,
)
```

The Python calls have the same filesystem side effects as the CLI. Their rich
return dataclasses are provisional; the run bundle is authoritative.

## Make one controlled change

Copy the config and change only the experiment seed and run name:

```shell
cp conf/hems/ippo_smoke_2node.py conf/hems/my_ippo_smoke.py
```

After the copied `config` dictionary, override only the two values you want to
change:

```python
config["seed"] = 43
config["run_name"] = "my_ippo_smoke"
```

The physical layout and profile requirements are unchanged, so the verified
`data/hems` package remains reusable. Train the copied config and compare the
two `resolved_config.json` and `metrics.jsonl` files.

For the three-home, 300-update GPU path, continue with
{doc}`tutorials/04_training_tutorial_1` or run `uv run --locked --no-dev python
docs/quickstart.py`. That larger example is not part of the CPU smoke acceptance
check.

## Next step

Read {doc}`concepts/scientific-semantics` before interpreting reward or
constraint values, then use {doc}`training` for resume and validation details.
