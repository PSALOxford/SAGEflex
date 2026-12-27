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

## EV charging example

In {doc}`../tutorials/4_customisation`, two charging sites share an import
limit. The project extends `DistNetEnv` in
{download}`envs/charging_env.py <../../demonstration_projects/ev_charging/envs/charging_env.py>`.
`ChargingEnv.build_network` adds the shared limit to the network constraints.
`ChargingEnv.constraints` measures excess import at each step.

```{literalinclude} ../../demonstration_projects/ev_charging/envs/charging_env.py
:language: python
:pyobject: ChargingEnv.build_network
```

The project sets `environment=ChargingEnv` in `conf/mappo.py`. The MADDPG
configuration imports the same settings. See {doc}`../reference/environment-contract`
for the input and output shapes.
