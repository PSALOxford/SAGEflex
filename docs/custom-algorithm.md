---
orphan: true
---

# Custom Algorithms

SAGEflex keeps an algorithm in one readable module. The experiment shell knows
only its `AlgorithmEntry`; it does not inspect the learner state, rebuild the
policy network, or branch on an algorithm name.

The boundary has five parts:

- `TrainingConfig` contains user-facing hyperparameters;
- `LearnerState` is the complete JAX state advanced by training;
- `Learner` exposes one compiled update and policy export functions;
- `Policy` owns inference parameters and action selection;
- `AlgorithmEntry` connects those objects to the explicit algorithm catalog.

IPPO and MAPPO share this boundary, but not an inheritance hierarchy. Their
networks, rollout, advantages, losses, and updates remain ordinary top-to-bottom
research code in their own modules. `primal_dual.py` is a smaller constraint
method reused by the explicit `prdl-ippo` and `prdl-mappo` catalog entries.

## 1. Start with the numerical update

Create one importable module beside your experiment config. Give the algorithm
one exact canonical name and a configuration dataclass. Names are neither
lowercased nor aliased. Maintained built-ins live under
`src/sageflex/algorithms/`, but a research project does not need to modify that
package.

```python
# projects/my_study/my_algorithm.py
from dataclasses import dataclass
from typing import Any, ClassVar

from flax import serialization, struct
import jax
import jax.numpy as jnp

from sageflex.algorithms import (
    AlgorithmCapabilities,
    AlgorithmEntry,
    ControllerContext,
    EnvMetadata,
    EpisodeBatch,
    Learner,
    PolicyArtifact,
    PolicyInfo,
    TrainMetrics,
    build_env_metadata,
    validate_capabilities,
    BaseTrainingConfig,
)


ALGORITHM_NAME = "my_algorithm"

MY_CAPABILITIES = AlgorithmCapabilities(
    action_types=("continuous",),
    observation_rank=1,
    action_rank=1,
    homogeneous_observations=True,
    homogeneous_actions=True,
    constraint_regime="soft",
)


@dataclass(frozen=True)
class TrainingConfig(BaseTrainingConfig):
    algorithm: str = ALGORITHM_NAME
    constraint_regime: str | None = "soft"
    network_name: str = "hems"
    num_updates: int = 100


@struct.dataclass
class MyLearnerState:
    parameters: jax.Array  # float32 (A, D_action)
    update_count: jax.Array  # int32 scalar
```

`EpisodeBatch` is the compact profile tree supplied to each learner update.
Every signal leaf is `float32 (B, P_group, T)`: batch, retained source profiles,
and episode time. Keep file I/O and profile lookup out of the compiled update.

The implementation class may own algorithm-specific helpers, but the public
training boundary stays small. The update below is intentionally a plumbing
example: replace `_loss` with the actual objective and keep the
resulting state and metrics on device.

```python
class MyLearner:
    metric_names = ("loss",)

    def __init__(self, config: TrainingConfig, metadata: EnvMetadata):
        self.config = config
        self.metadata = metadata
        self.learn_chunk = jax.jit(self._learn_chunk)

    def init(self, key: jax.Array) -> MyLearnerState:
        del key
        action_dim = self.metadata.action_specs[0].shape[0]
        parameters = jnp.zeros(
            (len(self.metadata.agent_names), action_dim),
            dtype=jnp.float32,
        )
        return MyLearnerState(
            parameters=parameters,
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def _loss(
        self,
        parameters: jax.Array,
        episode_batch: EpisodeBatch,
    ) -> jax.Array:
        # Replace this demonstrator with the research objective. It uses a real
        # compact batch leaf so the host-to-learner data flow is explicit.
        mean_import_price = jnp.mean(
            episode_batch["agent"]["import_price"],
            dtype=jnp.float32,
        )
        target = -mean_import_price
        return jnp.mean(
            jnp.square(jnp.tanh(parameters) - target),
            dtype=jnp.float32,
        )

    def _learn_chunk(
        self,
        state: MyLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MyLearnerState, TrainMetrics]:
        loss, gradients = jax.value_and_grad(self._loss)(
            state.parameters,
            episode_batch,
        )
        parameters = state.parameters - self.config.learning_rate * gradients
        next_state = state.replace(
            parameters=parameters,
            update_count=state.update_count + jnp.asarray(1, dtype=jnp.int32),
        )
        return next_state, TrainMetrics(
            values=jnp.asarray((loss,), dtype=jnp.float32),  # float32 (M,)
        )
```

Real algorithms normally use `jax.lax.scan` and `jax.vmap` inside
`learn_chunk`. The common runner calls this compiled boundary once per learner
update, groups `config.chunk_updates` calls into one transaction, reduces the
small metric vectors on device, and synchronizes only at explicit
checkpoint/validation/logging boundaries. Do not perform host logging, NumPy
conversion, checkpoint I/O, or CSV access inside the learner.

## 2. Implement the inference-only `Policy`

Evaluation receives a `Policy`, never a trainer or optimizer state. A
feed-forward continuous policy can use an empty state tuple:

```python
@dataclass(frozen=True, slots=True)
class MyPolicyConfig:
    pass


@struct.dataclass
class MyPolicy:
    parameters: jax.Array  # float32 (A, D_action)
    metadata: EnvMetadata = struct.field(pytree_node=False)
    info_names: ClassVar[tuple[str, ...]] = ()

    def initial_state(self, batch_shape: tuple[int, ...]) -> tuple[()]:
        del batch_shape
        return ()

    def prepare_episode(
        self,
        policy_state: tuple[()],
        context: ControllerContext,
    ) -> tuple[()]:
        del context
        return policy_state

    def reset(
        self,
        policy_state: tuple[()],
        episode_start: jax.Array,
    ) -> tuple[()]:
        del episode_start
        return policy_state

    def act(
        self,
        policy_state: tuple[()],
        time_step,
        key: jax.Array,
        *,
        deterministic: bool,
    ) -> tuple[dict[str, jax.Array], tuple[()], PolicyInfo]:
        del key, deterministic
        first_obs = time_step.observations[self.metadata.agent_names[0]]
        batch_shape = first_obs.shape[:-1]
        num_agents, action_dim = self.parameters.shape
        parameter_shape = (
            num_agents,
            *(1 for _ in batch_shape),
            action_dim,
        )
        means = jnp.broadcast_to(
            jnp.tanh(self.parameters).reshape(parameter_shape),
            (num_agents, *batch_shape, action_dim),
        )  # float32 (A, *batch_shape, D_action)
        actions = {
            name: means[agent_index]
            for agent_index, name in enumerate(self.metadata.agent_names)
        }
        info = PolicyInfo(
            values=jnp.empty(
                (num_agents, *batch_shape, 0),
                dtype=jnp.float32,
            ),
        )
        return actions, policy_state, info
```

The evaluator owns RNG progression. `Policy.act` consumes the supplied key and
must not hide another random stream. A recurrent algorithm returns its real
carry from `initial_state` and applies the vectorized `episode_start` mask in
`reset`.

Add policy construction and export to the implementation:

```python
    # Methods on MyLearner:
    def make_policy(self, state: MyLearnerState) -> MyPolicy:
        return MyPolicy(state.parameters, self.metadata)

    def export_policy(
        self,
        state: MyLearnerState,
        metadata: EnvMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError("Policy metadata does not match the learner.")
        return PolicyArtifact(
            algorithm=ALGORITHM_NAME,
            payload=serialization.to_bytes(state.parameters),
            policy_config=MyPolicyConfig(),
        )
```

This artifact is deliberately inference-only. Do not treat its parameter
payload as optimizer state. Exact resume uses a separate versioned checkpoint
containing the complete `MyLearnerState`, runner counters, normalization, and
scenario iterator cursor.

## 3. Define one `AlgorithmEntry`

The entry performs capability checks before JIT compilation, builds the small
`Learner` value, and decodes only its own policy payload:

```python
def _build_learner(config: TrainingConfig, env: Any) -> Learner:
    metadata = build_env_metadata(env)
    validate_capabilities(ALGORITHM_NAME, MY_CAPABILITIES, metadata)
    implementation = MyLearner(config, metadata)
    return Learner(
        num_updates=config.num_updates,
        episode_steps_per_update=config.episode_length,
        metric_names=implementation.metric_names,
        init=implementation.init,
        learn_chunk=implementation.learn_chunk,
        make_policy=implementation.make_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialization.to_bytes,
        restore_state=serialization.from_bytes,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvMetadata,
) -> MyPolicy:
    validate_capabilities(ALGORITHM_NAME, MY_CAPABILITIES, metadata)
    if artifact.algorithm != ALGORITHM_NAME:
        raise ValueError(
            f"my_algorithm cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, MyPolicyConfig):
        raise TypeError("my_algorithm requires MyPolicyConfig.")

    action_dim = metadata.action_specs[0].shape[0]
    template = jnp.zeros(
        (len(metadata.agent_names), action_dim),
        dtype=jnp.float32,
    )
    parameters = serialization.from_bytes(template, artifact.payload)
    return MyPolicy(parameters, metadata)


def _decode_policy_config(type_name, fields) -> MyPolicyConfig:
    expected = f"{MyPolicyConfig.__module__}:{MyPolicyConfig.__qualname__}"
    if type_name != expected:
        raise ValueError(
            f"my_algorithm policy config must be {expected!r}."
        )
    return MyPolicyConfig(**fields)


MY_ALGORITHM_ENTRY = AlgorithmEntry(
    name=ALGORITHM_NAME,
    config_type=TrainingConfig,
    capabilities=MY_CAPABILITIES,
    build=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
)
```

If an algorithm differentiates through environment rewards, raw constraint
margins, actions, inputs, or selected parameters, declare those exact paths in
`AlgorithmCapabilities.differentiability`. The builder rejects an environment
whose `DifferentiabilitySignature` does not certify them before tracing. See
`differentiable_hems.py` for the smallest complete example; it uses the public
environment transition and signed raw margins directly rather than passing
through PPO.

## 4. Select the project-local entry explicitly

Keep the entry in the algorithm module and import it from the ordinary Python
config. The entry is a module variable outside the serializable `config`
dictionary:

```python
# projects/my_study/experiment.py
from my_algorithm import MY_ALGORITHM_ENTRY

algorithm_entry = MY_ALGORITHM_ENTRY
```

The config loader reads `entry.config_type`; training calls `entry.build`;
evaluation calls `entry.load_policy`. The imported algorithm file is captured
under the run bundle's `local_source/` directory and participates in source
identity. Resume and evaluation therefore reconstruct the same entry.

Project-local entries cannot replace maintained built-in names. There is no
decorator, mutable registry, directory scan, or entry-point discovery. Add an
entry to `src/sageflex/algorithms/catalog.py` only when contributing a new
maintained built-in to SAGEflex itself.

The repository ignores `projects/` intentionally. Your working algorithm and
experiment config remain local, while every run captures the imported source
under its authoritative `local_source/` bundle for reproducibility.

## 5. Write a config and run it

Create a normal Python config. The exact `algorithm` value selects the entry:

```python
# projects/my_study/experiment.py
from my_algorithm import MY_ALGORITHM_ENTRY
from sageflex.envs import HEMS

algorithm_entry = MY_ALGORITHM_ENTRY

config = dict(
    data_path="hems",
    algorithm="my_algorithm",
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=42,
    learning_rate=1e-3,
    num_updates=100,
    hours=24,
    dt=0.25,  # episode_length is derived as 96
    num_parallel_envs=8,  # eight environment instances step simultaneously
    test_prop=0.25,
    validation_prop=0.125,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    data_storage="auto",
    chunk_updates=10,
    checkpoint_every_chunks=1,
    validation_every_chunks=1,
    profile_data={
        # Create data/hems before training with init-data and verify-data.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=8.0,
                    max_power=3.5,
                    end_soc_target=4.0,
                ),
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                ),
            ],
        ),
    ],
)
```

Run the same commands as a bundled algorithm:

```bash
sageflex init-data --config projects/my_study/experiment.py
sageflex verify-data data/hems --config projects/my_study/experiment.py
sageflex train projects/my_study/experiment.py
sageflex evaluate runs/<run>
```

The shared runner creates the compact provider, passes one explicit
`EpisodeBatch` to each learner update, atomically checkpoints the complete
learner state, selects only from validation metrics, and later loads the
inference payload through `MY_ALGORITHM_ENTRY.load_policy`. Evaluation never
reconstructs `MyLearner` or its optimizer.

The run bundle records the exact algorithm name, environment and array shapes,
source/callable provenance, dataset and training-only normalization identity,
and checkpoint/policy format versions. Keep the implementation in a Git-tracked
module, or define the relevant callable directly in the copied config, so a
compatible checkout can reconstruct it exactly.

## 6. Test the real boundaries

Place tests under `tests/unit/algorithms/`. A useful minimum is:

1. exact catalog lookup returns `MY_ALGORITHM_ENTRY` and the config loader
   creates `TrainingConfig`;
2. capability validation reports incompatible observation/action shapes before
   JIT;
3. one small `learn_chunk` returns the declared `float32 (M,)` metrics and
   increments the complete learner state;
4. `serialize_state -> restore_state` preserves every optimizer/RNG/update leaf;
5. `export_policy -> load_policy -> act` preserves deterministic actions;
6. mathematical helpers match hand-computed values on a tiny input.

An artifact round-trip test should exercise the public boundary:

```python
entry = MY_ALGORITHM_ENTRY
learner = entry.build(config, env)
metadata = build_env_metadata(env)
state = learner.init(jax.random.PRNGKey(0))
state, metrics = learner.learn_chunk(state, episode_batch)

artifact = learner.export_policy(state, metadata)
policy = entry.load_policy(artifact, metadata)
policy_state = policy.initial_state(())
actions, _, info = policy.act(
    policy_state,
    time_step,
    jax.random.PRNGKey(1),
    deterministic=True,
)
```

Keep expected numerical values in tests, not only shape assertions. For a new
advantage estimator or constraint scalarization, choose the smallest case that
can be calculated by hand and document the sign convention beside it. Use
`TimeStep.discount` and a separate validity mask for fixed-shape filler after
early termination.

Tutorial 10 turns this workflow into a terminal exercise. You create a small
MADDPG module and config in your own project directory, then explicitly run
`init-data`, `verify-data`, `train`, `evaluate`, and `plot-dispatch` in lifecycle
order.
