# CPU quickstart

Prepare data, run one IPPO update on CPU, evaluate the saved policy, and plot
dispatch. No external account is required; W&B is off. One update checks
installation, not policy quality.

```{admonition} Real-world data is the default
:class: important
Choosing `no` when `init-data` asks about custom data creates a reusable package
from 20 CLNR residential-demand traces, Oxford solar and temperature series
from Renewables.ninja, and Octopus Agile price records. These sources come from
different calendar periods. They were not measured together. See {doc}`reference/data`
for the exact dates, transformations, checksums, capacity limits, and
source-specific terms.
```

```{admonition} Full GPU training example
:class: tip
Use {doc}`tutorials/2_01_training_hems_ippo` for a three-site HEMS run and
saved results, or download {download}`quickstart.py`.
```

## 1. Install

From a fresh clone, install the CPU environment:

```shell
uv sync --dev
```

See {doc}`installation` for accelerator installation.

## 2. Initialise and verify the profiles

The smoke config declares `data_path="hems"`, which resolves to the repository
directory `data/hems`. Create it with the bundled source profiles:

```shell
uv run sageflex init-data --config conf/hems/ippo_smoke_2node.py
```

Use these answers:

| Prompt | Answer | Meaning |
| --- | ---: | --- |
| Source episode hours | `24` | Keeps complete daily trajectories reusable by smoke and full experiments. |
| Resolution in minutes | `15` | Matches `dt=0.25` hours. |
| Chronological source episodes | `8` | Provides eight consecutive daily source trajectories. |
| Provide custom data? | `no` | Uses compatible bundled profiles and skips detailed source menus. |

`init-data` sets the length of source trajectories. It does not fix the horizon
for all future experiments. The one-hour smoke config takes complete one-hour
episodes from this 24-hour timeline. The 24-hour HEMS configs reuse the same
package without new data generation.

Each experiment config determines the chronological train/test split.
Samples inside every episode remain in time order.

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

Expected output structure (numbers vary by run):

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

## Measured example

The Python workflow below was rerun on 2026-11-28 with Python 3.12.12,
JAX/jaxlib 0.11.1 and the CPU backend on an AMD EPYC 7453 host, restricted
to eight logical CPUs. Training, one-seed evaluation of one test episode,
dispatch replay and PNG generation completed in one process in 15.1 seconds.
Compilation and warm-up took 3.28 seconds. The evaluation cost was
0.0605 GBP for that one-hour episode. This checks the workflow, not policy
convergence. The verified dataset already existed; other jobs used separate
CPU cores. These are single-run timings, not a performance comparison.

## Python workflow

To prepare the data in Python instead of the shell, use the answers in
step 2. If you already verified `data/hems`, skip this cell.

```python
import sageflex

config = sageflex.load_config("conf/hems/ippo_smoke_2node.py")
profiles = sageflex.init_data(config=config)
report = sageflex.verify_data(profiles, config=config)
```

Train and evaluate the policy with the same config. CI runs this example
from {download}`quickstart_api.py`:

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

The Python calls write the same files as the CLI. Their returned dataclasses
are provisional; the run bundle is the experiment record.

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

For GPU battery-arbitrage training and saved results, continue with
{doc}`tutorials/2_01_training_hems_ippo`. The separate command
`uv run --locked --no-dev python docs/quickstart.py` runs the smaller
`conf/hems/ippo_quickstart.py` configuration. Neither is part of the CPU smoke
check.

## Next step

Read {doc}`concepts/scientific-semantics` before interpreting reward or
constraint values, then use {doc}`training` for resume and validation details.
To read the implementation, follow the
[first source reading](contributing.md#first-source-reading) route.
