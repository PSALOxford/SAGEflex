# Configure an experiment

Start by copying the commented reference config for the intended environment:

| Environment | Reference config |
| --- | --- |
| HEMS | `conf/hems/ippo.py` |
| Distribution | `conf/distnet/ippo_ieee13_d5.py` |
| Transmission--distribution | `conf/trans_distnet/prdl_mappo.py` |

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

1. Set `data_path` first. It is a subdirectory below repository `data/`.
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
  "import sageflex; print(sageflex.load_config('conf/hems/ippo.py'))"
```

If a layout or profile requirement changed, rerun `init-data` into a new data
subdirectory or verify that the existing package supports the new config.

## Parameter sharing

`agent_parameter_groups` maps agent names to explicit labels. Agents with the
same label share one parameter set if their observation, action, and network
signatures are compatible. Agents without a label remain independent. Execution
batching and parameter sharing are different choices.

See {doc}`../reference/configuration` for field definitions and `conf/README.md`
in the repository for maintained config names.
