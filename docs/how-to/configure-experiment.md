# Configure an experiment

For a runnable example in Python, choose a training notebook for
[HEMS](../tutorials/2_01_training_hems_ippo.ipynb),
[DistNetEnv](../tutorials/2_05_training_distnet_ippo.ipynb) or
[TransDistNetEnv](../tutorials/2_10_training_transdistnet_ippo.ipynb).

To edit a complete configuration, create a [research project](../reference/cli.md#research-projects)
and save {download}`the discrete HEMS example <../../tests/configs/hems/ippo.py>`
as `conf/ippo.py` inside it. Run the following commands from that project.
This example uses five discrete actions per device and 15-minute time steps.

Keep the config as a module-level Python dictionary named `config`.
Import the environment class and assign it to `environment`.
Import the required `AlgorithmDefinition` and assign it to `algorithm`.
Use this pattern for both built-in and project-local algorithms.

:::{warning}
Configuration files are trusted Python code, not passive data. `load_config`
executes the file and its project-local imports. Do not load a config obtained
from an untrusted issue, run directory, archive, or repository.
:::

## Change one scientific choice at a time

1. Set `data_path` first. It is a subdirectory below project `data/`.
2. Choose `algorithm`, `environment`, `network_name`, and `action_type`.
3. Set physical `hours` and `dt`. Do not set the derived `episode_length`.
4. Define agents and their ordered devices in `agent_configs`.
5. Map agent-, device-, and network-owned profiles in `profile_assignments`.
6. Set `num_parallel_envs`, rollout/update budget, and selection protocol.
7. Set `hidden_dims`, for example `(128, 64, 32)`. Use `actor_hidden_dims` and
   `critic_hidden_dims` for separate actor/critic structures when present.

`constraint_mode` is derived from the algorithm and must not be chosen in a
normal config.

Validate the file without starting training:

```shell
uv run python -c \
  "import sageflex; print(sageflex.load_config('conf/ippo.py'))"
```

If a layout or profile requirement changed, rerun `init-data` into a new data
subdirectory or verify that the existing package supports the new config.

## Parameter sharing

`agent_parameter_groups` maps agent names to explicit labels. Agents with the
same label share one parameter set if their observation, action, and network
signatures are compatible. Agents without a label remain independent. Execution
batching and parameter sharing are different choices.

See {doc}`../reference/configuration` for field definitions and
{doc}`../tutorials/4_customisation` for a complete project.
