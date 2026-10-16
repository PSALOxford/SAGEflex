---
orphan: true
---

# Custom Algorithms

SAGEflex keeps an algorithm in one readable module. The experiment runner uses
its `AlgorithmDefinition`. It does not inspect the learner state, rebuild the
policy network, or branch on the algorithm name.

The boundary has five parts:

- `TrainingConfig` contains user-facing hyperparameters;
- `LearnerState` is the complete JAX state advanced by training;
- `Learner` exposes one compiled update and policy export functions;
- `Policy` owns inference parameters and action selection;
- `AlgorithmDefinition` connects those objects to the experiment shell.

IPPO and MAPPO share this boundary, but not an inheritance hierarchy. Their
networks, rollout, advantages, losses, and updates remain ordinary top-to-bottom
research code in their own modules. `primal_dual.py` is a smaller constraint
method reused by the explicit `prdl-ippo` and `prdl-mappo` definitions.

Reuse small components, not another learner's control flow:

| Component | Location | Contract |
| --- | --- | --- |
| Gaussian sampling and statistics | `algorithms/tools/distributions.py` | Float32 arrays; sum log probability and entropy over the last action axis. Sampling takes an explicit key. |
| GAE | `algorithms/tools/advantages.py` | Matching `(T, ...)` reward, value, discount and validity arrays, plus a final `(...)` value. Invalid filler returns zero. |
| Gaussian policy network | `algorithms/tools/networks.py` | One hidden layer, action means and state-independent log standard deviation. The caller selects dimensions and initialization. |
| Execution groups | `algorithms/tools/execution_groups.py` | Exact compatible shapes; parameter sharing remains an explicit choice. |
| Rollout utilities | `algorithms/tools/rollout.py` | Episode slicing, observation assembly and validity masks. No loss or update logic. |

Define your own rollout and learning-batch records. Keep diagnostics separate
from the inputs to the loss. Construct Optax optimizers in your algorithm so
the learning rate, clipping and epsilon remain visible. The downloadable
MADDPG example already follows this approach; it needs no new learner base.

## 1. Start with the numerical update

Create one importable module beside your experiment config. Give the algorithm
one name and a configuration dataclass. SAGEflex preserves the name's case and
does not create aliases. Maintained built-ins live under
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
    AlgorithmDefinition,
    PolicyEpisodeContext,
    EnvironmentMetadata,
    EpisodeBatch,
    Learner,
    PolicyArtifact,
    PolicyDiagnostics,
    TrainingMetrics,
    build_environment_metadata,
    BaseTrainingConfig,
)


ALGORITHM_NAME = "my_algorithm"

@dataclass(frozen=True)
class TrainingConfig(BaseTrainingConfig):
    network_name: str = "hems"
    total_updates: int = 100
    steps_per_environment_per_update: int = 96


@struct.dataclass
class MyLearnerState:
    parameters: jax.Array  # float32 (A, D_action)
    update_count: jax.Array  # int32 scalar
```

`EpisodeBatch` is the compact profile tree supplied to each learner update.
Every signal leaf is `float32 (B, P_group, T)`: batch, retained source profiles,
and episode time. Keep file I/O and profile lookup out of the compiled update.

The runner calls `Learner.update` from a Python loop. Seed-parallel sweeps apply
`vmap` to this update. Keep the learner state's PyTree structure, shapes and
dtypes fixed across updates. Put parameters, optimizer state, RNG keys and
replay buffers in this state. Do not mutate Python objects
during an update. Use the key passed to `initialize`, not a training seed captured
when constructing the learner. This also lets independent seeds use the same
numerical function without sharing their training state.

The implementation class may own algorithm-specific helpers, but the public
training boundary stays small. The update below is intentionally a data-flow
example: replace `_loss` with the actual objective and keep the
resulting state and metrics on device.

```python
class MyLearner:
    metric_names = ("loss",)

    def __init__(self, config: TrainingConfig, metadata: EnvironmentMetadata):
        self.config = config
        self.metadata = metadata
        self._compiled_update = jax.jit(self._update)

    def initialize(self, key: jax.Array) -> MyLearnerState:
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

    def _update(
        self,
        state: MyLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MyLearnerState, TrainingMetrics]:
        loss, gradients = jax.value_and_grad(self._loss)(
            state.parameters,
            episode_batch,
        )
        parameters = state.parameters - self.config.learning_rate * gradients
        next_state = state.replace(
            parameters=parameters,
            update_count=state.update_count + jnp.asarray(1, dtype=jnp.int32),
        )
        return next_state, TrainingMetrics(
            metric_values=jnp.asarray((loss,), dtype=jnp.float32),  # float32 (M,)
        )

    def update(
        self,
        state: MyLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MyLearnerState, TrainingMetrics]:
        return self._compiled_update(state, episode_batch)
```

Real algorithms normally use `jax.lax.scan` and `jax.vmap` inside
`update`. The common runner calls this compiled boundary once per learner
update, groups `config.updates_per_chunk` calls into one transaction, reduces the
small metric vectors on device, and synchronizes only at explicit
checkpoint/validation/logging boundaries. Do not perform host logging, NumPy
conversion, checkpoint I/O, or CSV access inside the learner.

`build_policy(state)` and `export_policy(state, metadata)` receive the current
learner state without a runner-wide CPU copy. Arrays may still be on the host
immediately after checkpoint restoration. Select only inference parameters:
use JAX operations for `build_policy`, and serialize that subset for
`export_policy`. Full optimizer/replay state belongs in `serialize_state` for
resumable checkpoints, not in validation policies.

For a learner state with one top-level `rng` field, use
`serialize_learner_state` and `restore_learner_state` from
`sageflex.algorithms.tools`. They preserve both legacy `PRNGKey` arrays and
typed `jax.random.key` values, including the PRNG implementation. Plain Flax
serialization cannot encode typed keys; other RNG layouts need their own
explicit serializer.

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
    metadata: EnvironmentMetadata = struct.field(pytree_node=False)
    diagnostic_names: ClassVar[tuple[str, ...]] = ()

    def initial_state(self, batch_shape: tuple[int, ...]) -> tuple[()]:
        del batch_shape
        return ()

    def prepare_episode(
        self,
        policy_state: tuple[()],
        context: PolicyEpisodeContext,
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
    ) -> tuple[dict[str, jax.Array], tuple[()], PolicyDiagnostics]:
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
        diagnostics = PolicyDiagnostics(
            agent_diagnostics=jnp.empty(
                (num_agents, *batch_shape, 0),
                dtype=jnp.float32,
            ),
        )
        return actions, policy_state, diagnostics
```

The evaluator owns RNG progression. `Policy.act` consumes the supplied key and
must not hide another random stream. A recurrent algorithm returns its real
carry from `initial_state` and applies the vectorized `episode_start` mask in
`reset`.

Add policy construction and export to the implementation:

```python
    # Methods on MyLearner:
    def build_policy(self, state: MyLearnerState) -> MyPolicy:
        return MyPolicy(state.parameters, self.metadata)

    def export_policy(
        self,
        state: MyLearnerState,
        metadata: EnvironmentMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError("Policy metadata does not match the learner.")
        return PolicyArtifact(
            algorithm=ALGORITHM_NAME,
            parameter_bytes=serialization.to_bytes(state.parameters),
            policy_config=MyPolicyConfig(),
        )
```

This artifact is deliberately inference-only. Do not treat its parameter
bytes as optimizer state. Exact resume uses a separate versioned checkpoint
containing the complete `MyLearnerState`, runner counters, normalization, and
episode batch iterator cursor.

## 3. Define one `AlgorithmDefinition`

Keep compatibility checks beside the equations that need them. The definition
then builds the small `Learner` value and decodes only its own policy
parameters:

```python
def _validate_environment(metadata: EnvironmentMetadata) -> None:
    if metadata.action_type != "continuous":
        raise ValueError("my_algorithm requires continuous actions.")
    observation_shapes = tuple(
        specification.shape for specification in metadata.observation_specs
    )
    action_shapes = tuple(
        specification.shape for specification in metadata.action_specs
    )
    if any(len(shape) != 1 for shape in observation_shapes):
        raise ValueError("my_algorithm requires flat observations.")
    if any(len(shape) != 1 for shape in action_shapes):
        raise ValueError("my_algorithm requires flat action vectors.")
    if len(set(observation_shapes)) != 1:
        raise ValueError("my_algorithm requires equal observation shapes.")
    if len(set(action_shapes)) != 1:
        raise ValueError("my_algorithm requires equal action shapes.")


def _build_learner(config: TrainingConfig, env: Any) -> Learner:
    metadata = build_environment_metadata(env)
    _validate_environment(metadata)
    implementation = MyLearner(config, metadata)
    return Learner(
        total_updates=config.total_updates,
        steps_per_environment_per_update=config.episode_length,
        metric_names=implementation.metric_names,
        initialize=implementation.initialize,
        update=implementation.update,
        build_policy=implementation.build_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialization.to_bytes,
        restore_state=serialization.from_bytes,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> MyPolicy:
    _validate_environment(metadata)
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
    parameters = serialization.from_bytes(template, artifact.parameter_bytes)
    return MyPolicy(parameters, metadata)


def _decode_policy_config(type_name, fields) -> MyPolicyConfig:
    expected = f"{MyPolicyConfig.__module__}:{MyPolicyConfig.__qualname__}"
    if type_name != expected:
        raise ValueError(
            f"my_algorithm policy config must be {expected!r}."
        )
    return MyPolicyConfig(**fields)


MY_ALGORITHM = AlgorithmDefinition(
    name=ALGORITHM_NAME,
    config_class=TrainingConfig,
    build_learner=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="soft",
)
```

If an algorithm differentiates through the environment, state the derivative
coordinate and scalarized outputs in the algorithm documentation, then compare
autodiff with finite differences at representative operating points. During
training, reject non-finite gradients and power-flow steps that did not
converge. SAGEflex does not maintain a topology allowlist: a converged solve and
the documented equations, not a case name, determine whether the derivative is
mathematically meaningful.

## 4. Select the project-local definition explicitly

Keep the definition in the algorithm module and put that object directly in the
ordinary Python config:

```python
# projects/my_study/experiment.py
from my_algorithm import MY_ALGORITHM
```

The config loader reads `config["algorithm"].config_class`; training calls its
`build_learner`; evaluation calls its `load_policy`. The imported algorithm file is captured
under the run bundle's `local_source/` directory and participates in source
identity. Resume and evaluation therefore reconstruct the same definition.

Sibling project modules can be imported at module scope or later inside
`build_learner`, `load_policy`, or JAX-traced methods. Each config retains its own
local module cache; ordinary static imports are captured with the run. For
portable artifacts, avoid dynamically constructed import names. See
{doc}`architecture/adr/019-project-local-import-lifetime`.

There is no decorator, mutable registry, directory scan, or entry-point
discovery. A maintained built-in exports its definition from its own algorithm
module; a project-local algorithm follows the same rule.

The repository ignores `projects/` intentionally. Your working algorithm and
experiment config remain local, while every run captures the imported source
under its authoritative `local_source/` bundle for reproducibility.

## 5. Write a config and run it

Create a normal Python config. The exact `algorithm` value selects the definition:

```python
# projects/my_study/experiment.py
from my_algorithm import MY_ALGORITHM
from sageflex.envs import HEMS

config = dict(
    data_path="hems",
    algorithm=MY_ALGORITHM,
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=42,
    learning_rate=1e-3,
    total_updates=100,
    hours=24,
    dt=0.25,  # episode_length is derived as 96
    num_parallel_envs=8,  # eight environment instances step simultaneously
    test_fraction=0.25,
    validation_fraction=0.125,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    data_storage="auto",
    updates_per_chunk=10,
    checkpoint_interval_chunks=1,
    validation_interval_chunks=1,
    profile_assignments={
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
inference parameters through `MY_ALGORITHM.load_policy`. Evaluation never
reconstructs `MyLearner` or its optimizer.

The run bundle records the exact algorithm name, environment and array shapes,
source/callable provenance, dataset and training-only normalization identity,
and checkpoint/policy format versions. Imported project-local modules are copied
into `local_source/`, including modules in Git-ignored `projects/`. Saved runs
reconstruct those captured files rather than your subsequently edited working
copies; the SAGEflex package must still be source-compatible.

Keep local Python modules beside or below the config and use ordinary imports.
Capture does not make arbitrary file reads or nested `load_config` calls using
computed paths portable. In particular, a saved `config.py` has a new location:
do not rely on the original `__file__` parent-directory layout.

## 6. Test the real boundaries

Place tests under `tests/unit/algorithms/`. A useful minimum is:

1. config loading resolves `MY_ALGORITHM` and creates
   `TrainingConfig`;
2. the algorithm's local checks report incompatible observation/action shapes
   before JIT;
3. one small `update` returns the declared `float32 (M,)` metrics and
   increments the complete learner state;
4. `serialize_state -> restore_state` preserves every optimizer/RNG/update leaf;
5. `export_policy -> load_policy -> act` preserves deterministic actions;
6. mathematical helpers match hand-computed values on a tiny input.

An artifact round-trip test should exercise the public boundary:

```python
definition = MY_ALGORITHM
learner = definition.build_learner(config, env)
metadata = build_environment_metadata(env)
state = learner.initialize(jax.random.PRNGKey(0))
state, metrics = learner.update(state, episode_batch)

artifact = learner.export_policy(state, metadata)
policy = definition.load_policy(artifact, metadata)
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
