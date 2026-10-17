# Tutorial 6: Customize a research environment

Create a custom environment and config. Prepare data in the terminal, then
train and evaluate in Python.

The final project contains only two files:

```text
projects/custom_env/
├── research_hems.py   # device physics and the RL formulation
└── experiment.py      # fleet, data, algorithm, and hyperparameters
```

Keep both files in your project; no package-source edit is needed.

## 1. Choose where to make the change

Before writing code, decide what kind of change you are making:

| You want to change… | Put the change in… |
| --- | --- |
| battery size, power rating, timestep, or an existing limit | `experiment.py` |
| the physics of one appliance | one device block and `DeviceSpec` |
| state, actions, observations, costs, constraints, or rewards | a small `GridEnv` subclass |
| the order of a complete step | the subclass's `step_env` method |
| electrical network physics | a `NetworkBlock`; see Tutorial 9 |

The normal physical order remains visible:

```text
actions -> devices -> home meters -> network -> next state
                                            -> costs
                                            -> constraints
                                            -> rewards
                                            -> observations
```

Override `step_env` only if the step order must change.

## 2. Set device parameters

Our example home has two batteries with different physical sizes:

```python
devices=[
    dict(
        type="battery",
        device_name="large_battery",
        capacity=10.0,
        max_power=4.0,
        end_soc_target=5.0,
    ),
    dict(
        type="battery",
        device_name="small_battery",
        capacity=6.0,
        max_power=2.0,
        end_soc_target=3.0,
    ),
]
```

The battery equations already exist, so these values belong in the config. Do
not create a new battery class just to change its capacity.

## 3. Add a device

We next add an always-on 0.5 kW load. Its physical equation is simply

$$
P_{\mathrm{fixed}}(t)=0.5\ \mathrm{kW}.
$$

`BlockFixedLoad.step_batch` returns that import-positive contribution.
`FIXED_LOAD_SPEC` tells the environment that the device is passive, owns no
physical state, and has no constraint fields:

```python
FIXED_LOAD_SPEC = DeviceSpec(
    type_name="fixed_load",
    block_class=BlockFixedLoad,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=5,
    q_over_p=0.0,
)
```

The constant load does not need a CSV signal. If your new device reads an
external time series, its `DeviceSpec` must also declare a `profile_schema`.
Tutorial 5 explains how to prepare the corresponding data, and the custom
device section of {doc}`../custom-environment` shows the schema boundary.

## 4. Change the control problem

`ResearchHEMS` changes five pieces of the standard HEMS formulation:

1. **State:** `cumulative_command` remembers the sum of earlier commands.
2. **Action:** each home sends one scalar, broadcast to both batteries.
3. **Observation:** each agent sees standard HEMS features, 5 kW substation
   headroom, and its command memory.
4. **Constraint:** the substation margin uses one explicit 5 kW threshold.
5. **Reward:** large commands receive a small quadratic penalty.

The state update is ordinary JAX code:

```python
def update_user_state(self, key, previous_state, actions, provisional_next_state):
    del key, provisional_next_state
    commands = self.mapping.stack_agent_dict(actions)[:, 0]
    return {
        "cumulative_command": (
            previous_state.user_state["cumulative_command"] + commands
        ).astype(jnp.float32)
    }
```

The signed constraint margin follows SAGEflex's convention: positive means
violated.

$$
m_{\mathrm{sub}}=|P_{\mathrm{sub}}|-5\ \mathrm{kW}, \qquad
v_{\mathrm{sub}}=\max(m_{\mathrm{sub}},0).
$$

Both the physical and normalized values use the same 5 kW threshold. This is
important: changing the raw constraint while keeping an unrelated
normalization scale would silently change the learning problem.

## 5. Change the first transition

`StartupLockoutHEMS` models one ordering change: the first requested action is
replaced by zero before the physical step.

```python
class StartupLockoutHEMS(ResearchHEMS):
    def step_env(self, key, state, actions, next_episode_step):
        first_step = state.t == 0
        applied_actions = {
            agent: jnp.where(first_step, jnp.zeros_like(action), action)
            for agent, action in actions.items()
        }
        return super().step_env(key, state, applied_actions, next_episode_step)
```

Calling `super().step_env(...)` ensures that device state, network physics,
cost, constraint, reward, observation, and telemetry all see the same applied
action. This is a startup lockout, not a one-step communication delay: after
the first step, the current requested action is applied immediately.

## 6. Create the reusable environment file

Run from the SAGEflex repository root:

```bash
mkdir -p projects/custom_env
nano projects/custom_env/research_hems.py
```

The repository ignores `projects/` so this research environment stays local.
Completed runs still capture its exact imported source for reproducibility.

Copy the complete source rendered below into the editor. It is also available
as {download}`research_hems.py <examples/research_hems.py>`.

```{literalinclude} examples/research_hems.py
:language: python
:linenos:
```

Save and close the file. The class-level `device_specs` line is the connection
between the new device and the environment:

```python
device_specs = (*DEVICE_SPECS, FIXED_LOAD_SPEC)
```

`DEVICE_SPECS` is the built-in device catalog imported by the example. This
line keeps those devices and adds exactly one new type.

## 7. Create the experiment config

Open the second file:

```bash
nano projects/custom_env/experiment.py
```

Copy the complete config below, or use
{download}`the standalone file <examples/research_hems_experiment.py>`.

```{literalinclude} examples/research_hems_experiment.py
:language: python
:linenos:
```

Select the class in the config:

```python
from research_hems import StartupLockoutHEMS

config = dict(
    environment=StartupLockoutHEMS,
    # ordinary data, fleet, algorithm, and training fields follow
)
```

`environment` is the exact class used for data-schema resolution,
environment construction, provenance, resume, and evaluation. Another IPPO or
MAPPO config in the same directory may import the same continuous-action
environment class.

Check the files with the normal loader:

```python
import sageflex

config = sageflex.load_config('projects/custom_env/experiment.py')
print(config.environment.__name__, config.episode_length)
```

Expected output ends with:

```text
StartupLockoutHEMS 8
```

## 8. Initialize the data package

Data initialization remains mandatory even though `fixed_load` itself needs no
CSV. The existing agent, demand, and solar signals still do:

```bash
uv run sageflex init-data --config projects/custom_env/experiment.py
```

For this example, answer:

```text
Episode duration in hours: 2
Time resolution in minutes: 15
Number of complete episode trajectories: 8
Do you want to provide any custom agent, device, or network data? no
```

Choosing `no` fills `data/tutorial_custom_env/` from compatible bundled
defaults. If the new device had declared a time-series schema, running
`init-data --config ...` would also generate that device's exact CSV template.

## 9. Verify the data package

```bash
uv run sageflex verify-data data/tutorial_custom_env --config projects/custom_env/experiment.py
```

Verification resolves `StartupLockoutHEMS.device_specs`, checks every required
group against the config, and writes `verification.json`. Fix any reported
schema, range, resolution, source-count, or assignment error before training.

## 10. Train, evaluate, and inspect dispatch

Continue in Python with the config loaded above:

```python
training = sageflex.train(config)
```

The supplied config runs only three IPPO updates. It checks the complete custom
environment lifecycle; it is not a converged performance claim.

```python
evaluation = sageflex.evaluate(
    training.run_directory, evaluation_seeds=(101, 202),
)
dispatch_path = sageflex.plot_dispatch(
    training.run_directory, evaluation_seed=101, episode_index=0,
)
```

The run bundle captures `research_hems.py` under `local_source/`. Evaluation
therefore reconstructs the environment that actually produced the policy,
rather than importing whichever project file happens to exist later.

## Next step

Use {doc}`../custom-environment` for method signatures and state requirements,
or {doc}`09_custom_network_block` to replace the electrical model.
