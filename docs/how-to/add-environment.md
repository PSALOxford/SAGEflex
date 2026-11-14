# Add an environment or change RL signals

For a research experiment, keep the environment class in the project module
and select it explicitly with `environment`. Do not modify a global
registry.

## Start from `GridEnv`

Override only the scientific method that changes:

| Research change | Method |
| --- | --- |
| extra fixed-shape state | `State`, `build_state`, `initial_user_state`, `update_user_state` |
| action leaf or mapping | `define_action_spaces`, `apply_actions` |
| information available to agents | `get_obs`, `observation_spec` |
| centralized critic-only information | `get_global_state(state, observations)` |
| physical/network cost | `costs` |
| named violation or margin | `constraints` |
| learning objective | `rewards` |
| task end condition | `termination` |
| genuinely different ordering | `step_env` |
| network physics | `build_network`, `network_step`, `constraints` |

`rewards` defines the environment reward. Built-in PPO learners separately
subtract constraint penalties in `_collect_trajectories`. Changing `rewards`
does not disable those penalties; see {doc}`../reference/algorithms`.

Preserve exact tree, shape, and dtype across reset and step. Research equations
must run eagerly and under the JAX transforms claimed by the experiment.

Hooks receive arrays, not agent dictionaries. Actions and observations are
concatenated in configured agent order without padding; `rewards` returns
float32 `(num_agents,)`. Declare each agent's observation width in
`observation_spec()` when overriding `get_obs`. Public `reset` and `step`
format these arrays as agent dictionaries. See the
{ref}`numerical training interface <numerical-training-interface>`.

## Select it in the config

```python
from research_hems import ResearchHEMS

config = dict(
    environment=ResearchHEMS,
    # the remaining ordinary experiment fields
)
```

The class must be defined at module scope so the run bundle can record its
module-qualified identity and reconstruct its source.

## Complete example and invocation

Download {download}`research_hems.py <../tutorials/examples/research_hems.py>`
and {download}`research_hems_experiment.py <../tutorials/examples/research_hems_experiment.py>`,
copy them into one local project directory, then run:

```shell
mkdir -p projects/research_hems
cp docs/tutorials/examples/research_hems.py projects/research_hems/research_hems.py
cp docs/tutorials/examples/research_hems_experiment.py projects/research_hems/experiment.py
uv run sageflex init-data --config projects/research_hems/experiment.py
uv run sageflex verify-data data/tutorial_custom_env \
  --config projects/research_hems/experiment.py
uv run sageflex train projects/research_hems/experiment.py
```

The repository ignores `projects/`; the downloaded documentation examples are
the maintained, tested copies. Detailed method contracts are in
{doc}`../custom-environment` and {doc}`../reference/environment-contract`.
