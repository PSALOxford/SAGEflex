# Configure an experiment

For a runnable example in Python, choose a training notebook for
[HEMS](../tutorials/2_01_training_hems_ippo.ipynb),
[DistNetEnv](../tutorials/2_05_training_distnet_ippo.ipynb) or
[TransDistNetEnv](../tutorials/2_10_training_transdistnet_ippo.ipynb).

## Edit settings in Python

```python
import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, IPPO)
config.learning_rate = 0.001
config.training_updates = 500
config.num_parallel_envs = 128
config.agent_configs[0]["devices"][0]["capacity"] = 2000.0

training = sageflex.train(config)
evaluation = sageflex.evaluate(training.run_directory, data_path="three_sites/test")
```

The first device at site A now has a capacity of 2,000 kWh. Its power rating
and target charge are separate settings. Edit the same object again and call
`train` to start a new run. Evaluation and checkpoint resume use the saved
settings for the chosen run. NumPy scalars work for numeric settings.
The training snapshot uses Python integers for batch sizes and chunk intervals
so larger counts do not overflow a small NumPy integer. To reuse an external
verified profile package, set `config.data_path` to its absolute path.
Both strings and `pathlib.Path` objects work.

`episode_length` follows `hours / dt`. Match `dt` to the data interval and
choose `steps_per_environment_per_update` for the rollout you want.

## Reuse an experiment

SAGEflex writes the final inputs to `config.py` in every run directory.
A sweep saves its base configuration at the top level and the actual
parameters and seed inside each training run.

```python
config = sageflex.load_config(training.run_directory / "config.py")
config.agent_configs[0]["devices"][0]["capacity"] = 1500.0
next_run = sageflex.train(config)
```

To repeat a run from the command line, run
`sageflex train results/runs/<run>/config.py`. To resume an interrupted
run at its last checkpoint, use `sageflex train --resume results/runs/<run>`.
Keep the original run intact. Editing its files invalidates the recorded hashes.

## Keep custom code reproducible

Put your custom algorithms, environments, devices and reward functions in
importable project modules. The generated `config.py` refers to the same
modules. Keep your project code and dependencies under version control.
If you define a class in a notebook, run its definition again before loading
a configuration that imports it from `__main__`. Use named functions for
configuration fields.

## Use a Python file

To share an experiment as a script, create a [research project](../reference/cli.md#research-projects)
and save {download}`the discrete HEMS example <../../tests/configs/hems/ippo.py>`
as `conf/ippo.py` inside it. Run the following commands from that project.
This example uses five discrete actions per device and 15-minute time steps.

In that file, define a module-level Python dictionary named `config`.
Import the environment class and assign it to `environment`.
Import the required `AlgorithmDefinition` and assign it to `algorithm`.
Use this pattern for both built-in and project-local algorithms.

:::{warning}
Configuration files are trusted Python code, not passive data. `load_config`
executes the file and its project-local imports. Do not load a config obtained
from an untrusted issue, run directory, archive, or repository.
:::

## Change one scientific choice at a time

1. Set `data_path`. Relative paths resolve under the project `data/` directory.
   An absolute path points directly to the dataset.
2. Choose `algorithm`, `environment`, `network_name`, and `action_type`.
3. Set physical `hours` and `dt`. Do not set the derived `episode_length`.
4. Define agents and their ordered devices in `agent_configs`.
5. Map agent-, device-, and network-owned profiles in `profile_assignments`.
6. Set `num_parallel_envs`, rollout/update budget, and selection protocol.
7. Set `hidden_dims`, for example `(128, 64, 32)`. Use `actor_hidden_dims` and
   `critic_hidden_dims` for separate actor/critic structures when present.

## Choose how to select a policy

The default `selection_strategy="final"` saves the last policy. To compare
checkpoints, use `"validation"` with a validation split and validation seeds.
The three-site example already supplies both. For example, to rank standard
GradMAP policies by feasibility and cost, set the following before training.

```python
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, GRADMAP)
config.selection_strategy = "validation"
config.selection_criterion = "constraint"
config.feasibility_tolerance = 1e-3
```

GradMAP still learns with fixed penalties. Omit `selection_criterion` to
rank by penalized return instead. Primal-dual algorithms always use
constraint-based validation. See [policy selection](../training.md#select-a-policy-without-test-leakage)
for the ranking rules.

## Check a configuration file

Validate the file without starting training:

```shell
uv run python -c \
  "import sageflex; print(sageflex.load_config('conf/ippo.py'))"
```

If the profile requirements change, update the CSV files and manifest, then
run `sageflex verify-data` with the new configuration.

## Parameter sharing

`agent_parameter_groups` maps agent names to explicit labels. Agents with the
same label share one parameter set if their observation, action, and network
signatures are compatible. Agents without a label remain independent. Execution
batching and parameter sharing are different choices.

See {doc}`../reference/configuration` for field definitions and
{doc}`../tutorials/4_customisation` for a complete project.
