# SAGEflex

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![conda](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml)
[![tests](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml)
![platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue)

SAGEflex is a JAX multi-agent reinforcement learning platform for coordinating
grid-edge flexibility resources such as batteries, heat pumps, and generators.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or
  [conda](https://docs.conda.io/)

## Install

Clone the repository and enter its root directory:

```bash
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

Install for CPU:

```bash
uv sync --dev
```

Linux users can instead select a hardware extra:

```bash
uv sync --dev --extra cuda12
uv sync --dev --extra tpu
```

For conda:

```bash
conda env create -f environment.yml
conda activate sageflex
pip install -e .
```

JAX on Windows is experimental. GPU and TPU acceleration are supported only on
Linux.

## Train and evaluate

SAGEflex has one public command-line surface. Run the included smoke experiment
from the repository root:

```bash
sageflex train conf/ippo_hems_smoke_2node.py
```

Training prints one authoritative run directory, for example
`runs/20260801T120000.000000Z_ippo_hems`. Evaluate the policy selected by that
run using only the directory:

```bash
sageflex evaluate runs/20260801T120000.000000Z_ippo_hems
```

The equivalent Python quickstart is deliberately small:

```python
import sageflex

config = sageflex.load_config("conf/ippo_hems_smoke_2node.py")
result = sageflex.train(config)
sageflex.evaluate(result.run_dir)
```

The run bundle contains the resolved config, portable dataset identity, source
and callable provenance, exact resumable checkpoints, inference-only policies,
and append-safe train/validation/test metrics. Resume an interrupted run with
the original config and the same directory:

```bash
sageflex train conf/ippo_hems_smoke_2node.py --resume runs/<run>
```

Direct environment loops use SAGEflex's functional `EnvState + TimeStep`
protocol:

```python
state, time_step = env.reset(key, episode_step)
state, time_step = env.step(step_key, state, actions, next_episode_step)
```

`time_step.observations` and `time_step.rewards` are agent-keyed; its global
observation is stored once. `terminated` is a task-defined end, `truncated` is
the finite data horizon, and `discount` is zero for either boundary. `step`
never auto-resets. This is a pre-1.0 breaking replacement for the old
`(observations, state)`/five-value environment API.

When the `uv` environment is not activated, prefix CLI commands with
`uv run`, for example `uv run sageflex train ...`.

All runtime data choices live in the Python experiment config. A config defines:

- `agent_configs`: the logical agents and their ordered concrete devices
- `profile_data`: one dataset directory containing `manifest.json`, plus a
  `shared` flag for every configured profile group
- `episode_length`: the number of timesteps in every episode
- `data_storage`: `auto`, `memory`, or `disk` for persistent compact `.npy`
  arrays built once from the manifest-backed CSV dataset

Training intentionally has no data-generation, validation-mode, or
provider-selection fallback. A relative `profile_data.path` is resolved from
the Python config's directory, never from the shell's working directory.
Evaluation accepts `--data-path` only as a machine-local relocation of the
recorded dataset: its portable content identity must still match. CSVs are
checked strictly when the provider is built, and Grain is the single episode
iterator for every storage mode.

Episode batches remain compact by profile group. Their signal leaves have
shape `(B, P_group, T)`, where `P_group` is the number of selected source
profiles retained for that group. With `shared=True`, one source profile is
stored once and mapped to all configured targets. Battery and generator
parameters stay entirely in `agent_configs`; they do not load time-series
data. Demand and solar are explicit non-controllable devices, while import and
export prices apply once at each logical agent's meter. Their datasets contain
unitless `[0, 1]` shapes; each block's required `peak_power_kW` converts the
gathered current value to physical power without expanding shared histories.

Device execution is driven by an explicit catalog. Configured blocks are
grouped into exact-size typed JAX batches, with passive batches executed before
controllable batches and the selected network; catalog order is preserved
inside each phase. Different static variants or dynamic-leaf shapes of one type
form separate batches, so the runtime does not pad devices into a universal
tensor. See the [custom environment
guide](docs/custom-environment.md#add-a-device-type) for the extension
contract.

Experiment behavior is composed with an immutable `EnvLogic`
rather than an environment subclass. A Python config can replace the device
catalog, fixed-shape user state, agent action mapping, observations,
accounting/reward, termination, transition, and evaluation telemetry. These
pure functions are expanded during JIT tracing; training keeps telemetry out of
its hot path, while the opt-in `step_with_telemetry` method returns
`(next_state, time_step, telemetry)` with schema-checked diagnostics for
evaluation. The public `env.mapping` toolkit exposes the exact agent/device
index maps plus float32 gather, scatter-sum, and action-broadcast operations,
so custom logic bundles do not rebuild ownership matrices or padded tensors.
See the [custom environment
guide](docs/custom-environment.md#compose-behavior-with-envlogic)
and the executable [environment-composition
tutorial](docs/tutorials/06_training_tutorial_3.ipynb).

See the [training guide](docs/training.md), [evaluation
guide](docs/evaluation.md), [sweeps and tracking
guide](docs/sweeps-and-tracking.md), and [dataset authoring
guide](docs/tutorials/06_dataset_authoring.md). The bundled files in
`src/sageflex/data/envs/example_device_data/` are a complete example.

The older v0.1 artifact validator remains separate legacy tooling. The runtime
reads only the compact v0.2 profile manifest and does not fall back to the
legacy preprocessing pipeline.

## Development

See the [developer guide](docs/contributing.md). Optional long-running checks
are documented in [tests/manual/README.md](tests/manual/README.md).
