"""Small direct-gradient learner for the certified four-step HEMS fixture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import (
    AlgorithmCapabilities,
    AlgorithmDefinition,
    PolicyEpisodeContext,
    DifferentiabilityRequirements,
    EnvironmentMetadata,
    EpisodeBatch,
    Learner,
    PolicyArtifact,
    PolicyDiagnostics,
    TrainingMetrics,
    build_environment_metadata,
    validate_capabilities,
)
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.algorithms.tools.rollout import (
    unstack_agent_actions,
    episode_next_time_indices,
    slice_episode_step,
)
from sageflex.envs.tools.differentiability import (
    HEMS_CERTIFIED_INITIAL_STATE,
    HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY,
)


ALGORITHM_NAME = "differentiable_hems"

_CERTIFIED_OUTPUTS = (
    "TimeStep.rewards['home']",
    "TimeStep.constraints.raw_agent_margins['soc_step_kWh']",
    "TimeStep.constraints.raw_agent_margins['soc_end_kWh']",
    "TimeStep.constraints.raw_agent_margins['temp_step_degC']",
    "TimeStep.constraints.raw_agent_margins['temp_end_degC']",
    "TimeStep.constraints.raw_agent_margins['gen_ramp_kW']",
    "TimeStep.constraints.raw_global_margins['substation_kW']",
)

DIFFERENTIABLE_HEMS_CAPABILITIES = AlgorithmCapabilities(
    action_types=("continuous",),
    observation_rank=1,
    action_rank=1,
    requires_homogeneous_observations=True,
    requires_homogeneous_actions=True,
    differentiability=DifferentiabilityRequirements(
        directions=(
            "continuous_actions->rewards",
            "continuous_actions->raw_signed_constraint_margins",
        ),
        inputs=("continuous_actions",),
        outputs=_CERTIFIED_OUTPUTS,
    ),
)


def _finite_float32(
    value: Any,
    name: str,
    *,
    must_be_positive: bool = False,
) -> np.float32:
    """Validate one scalar exactly as it will enter the compiled learner."""
    array = np.asarray(value)
    if (
        array.shape
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must be a real numeric scalar.")
    with np.errstate(over="ignore", invalid="ignore"):
        runtime_value = np.float32(array)
    if not np.isfinite(runtime_value) or (
        must_be_positive and runtime_value <= 0.0
    ):
        requirement = "finite and positive" if must_be_positive else "finite"
        raise ValueError(f"{name} must remain {requirement} in float32.")
    return runtime_value


@dataclass(frozen=True)
class TrainingConfig(BaseTrainingConfig):
    """Hyperparameters for direct differentiation through certified HEMS."""

    algorithm: str = ALGORITHM_NAME
    network_name: str = "hems"
    training_updates: int = 20
    reward_coefficient: float = 1.0
    margin_coefficients: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DifferentiableHEMSPolicyConfig:
    """Marker config; action shape is recovered from saved EnvironmentMetadata."""


@struct.dataclass
class DifferentiableHEMSLearnerState:
    """Direct action parameters and deterministic learner progress."""

    action_logits: jax.Array  # float32 (A, C)
    rng: jax.Array  # uint32 (2,)
    update_count: jax.Array  # int32 scalar


@struct.dataclass
class DifferentiableHEMSPolicy:
    """Stateless constant-action policy exported by the example learner."""

    action_logits: jax.Array  # float32 (A, C)
    agent_names: tuple[str, ...] = struct.field(pytree_node=False)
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
        time_step: Any,
        key: jax.Array,
        *,
        deterministic: bool,
    ) -> tuple[dict[str, jax.Array], tuple[()], PolicyDiagnostics]:
        del key, deterministic
        actions = jnp.tanh(self.action_logits).astype(jnp.float32)
        action_by_agent = unstack_agent_actions(self.agent_names, actions)
        first_observation = time_step.observations[self.agent_names[0]]
        batch_shape = first_observation.shape[:-1]
        if batch_shape:
            action_by_agent = {
                name: jnp.broadcast_to(
                    value,
                    batch_shape + value.shape,
                )
                for name, value in action_by_agent.items()
            }
        return (
            action_by_agent,
            policy_state,
            PolicyDiagnostics(
                agent_diagnostics=jnp.zeros(
                    (len(self.agent_names), *batch_shape, 0),
                    dtype=jnp.float32,
                )
            ),
        )


class DifferentiableHEMSLearner:
    """Directly minimise reward and signed-margin objectives through HEMS."""

    def __init__(self, config: TrainingConfig, env: Any):
        self.env = env
        self.metadata = build_environment_metadata(env)
        validate_capabilities(
            ALGORITHM_NAME,
            DIFFERENTIABLE_HEMS_CAPABILITIES,
            self.metadata,
        )
        if config.algorithm != ALGORITHM_NAME:
            raise ValueError(
                f"DifferentiableHEMSLearner expects algorithm={ALGORITHM_NAME!r}, "
                f"got {config.algorithm!r}."
            )
        if config.action_type != self.metadata.action_type:
            raise ValueError(
                "config.action_type must match the built environment: "
                f"{config.action_type!r} != {self.metadata.action_type!r}."
            )
        if (
            type(config.num_agents) is not int
            or config.num_agents != len(self.metadata.agent_names)
        ):
            raise ValueError(
                "config.num_agents must match the built environment: "
                f"{config.num_agents!r} != {len(self.metadata.agent_names)}."
            )
        if (
            self.metadata.differentiability.certification_id
            != HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY.certification_id
        ):
            raise ValueError(
                "differentiable_hems requires the exact "
                "hems-copper-plate/action-v2 certificate."
            )
        if len(self.metadata.agent_names) != 1 or env.episode_length != 4:
            raise ValueError(
                "differentiable_hems requires one agent and a four-step episode."
            )
        if (
            type(config.num_parallel_envs) is not int
            or config.num_parallel_envs != 1
        ):
            raise ValueError("differentiable_hems requires num_parallel_envs=1.")
        if (
            type(config.episode_length) is not int
            or config.episode_length != env.episode_length
        ):
            raise ValueError(
                "config.episode_length must match the built environment: "
                f"{config.episode_length!r} != {env.episode_length}."
            )

        self.agent_raw_names = tuple(
            constraint.raw_name for constraint in env.agent_constraint_specs
        )
        self.global_raw_names = ("substation_kW",)
        if self.global_raw_names[0] not in set(
            env.global_constraint_raw_names.values()
        ):
            raise ValueError(
                "The certified HEMS environment must expose substation_kW."
            )
        all_raw_names = (*self.agent_raw_names, *self.global_raw_names)
        unknown_coefficients = set(config.margin_coefficients) - set(all_raw_names)
        if unknown_coefficients:
            raise ValueError(
                "Unknown raw margin coefficients: "
                f"{tuple(sorted(unknown_coefficients))}."
            )
        self.margin_coefficients = jnp.asarray(
            [
                _finite_float32(
                    config.margin_coefficients.get(name, 0.0),
                    f"margin_coefficients[{name!r}]",
                )
                for name in all_raw_names
            ],
            dtype=jnp.float32,
        )  # float32 (C_agent + C_global,)
        self.learning_rate = jnp.asarray(
            _finite_float32(
                config.learning_rate,
                "learning_rate",
                must_be_positive=True,
            ),
            dtype=jnp.float32,
        )
        self.reward_coefficient = jnp.asarray(
            _finite_float32(config.reward_coefficient, "reward_coefficient"),
            dtype=jnp.float32,
        )
        self.initial_state_arrays = tuple(
            jnp.asarray(values, dtype=jnp.float32)
            for values in HEMS_CERTIFIED_INITIAL_STATE
        )  # three float32 (D_device,) arrays in physical-state field order
        self.metric_names = (
            "loss",
            "reward_sum",
            *(f"margin_{name}" for name in all_raw_names),
        )
        self._compiled_update = jax.jit(self._update)

    def initialize(self, key: jax.Array) -> DifferentiableHEMSLearnerState:
        action_dim = self.metadata.action_specs[0].shape[0]
        return DifferentiableHEMSLearnerState(
            action_logits=jnp.zeros(
                (len(self.metadata.agent_names), action_dim),
                dtype=jnp.float32,
            ),
            rng=key,
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def rollout_totals(
        self,
        action_logits: jax.Array,
        episode_batch: EpisodeBatch,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Sum one rollout's rewards and raw margins without breaking gradients.

        ``action_logits`` is float32 ``(A, C)``. Its tanh-mapped action is held
        constant over all ``T`` profile steps. The result is one float32 reward
        scalar and float32 margin sums ``(M,)`` in agent-then-global raw-name
        order.
        """
        reset_key, rollout_key = jax.random.split(key)
        initial_step = jax.tree.map(
            lambda values: values[0],
            slice_episode_step(episode_batch, 0),
        )
        env_state, _ = self.env.reset_from_state(
            reset_key,
            initial_step,
            self.initial_state_arrays,
        )
        actions = jnp.tanh(action_logits).astype(jnp.float32)  # float32 (A, C)
        actions_by_agent = unstack_agent_actions(
            self.metadata.agent_names,
            actions,
        )
        next_indices = episode_next_time_indices(
            num_steps=self.env.episode_length,
            episode_length=self.env.episode_length,
        )  # int32 (T,)
        step_keys = jax.random.split(rollout_key, self.env.episode_length)

        def step(state: Any, inputs: tuple[jax.Array, jax.Array]):
            step_key, next_index = inputs
            next_step = jax.tree.map(
                lambda values: values[0],
                slice_episode_step(episode_batch, next_index),
            )
            next_state, time_step = self.env.step(
                step_key,
                state,
                actions_by_agent,
                next_step,
            )
            rewards = jnp.stack(
                [time_step.rewards[name] for name in self.metadata.agent_names]
            ).astype(jnp.float32)  # float32 (A,)
            agent_margins = jnp.stack(
                [
                    time_step.constraints.raw_agent_margins[name]
                    for name in self.agent_raw_names
                ],
                axis=-1,
            ).astype(jnp.float32)  # float32 (A, C_agent)
            global_margins = jnp.stack(
                [
                    time_step.constraints.raw_global_margins[name]
                    for name in self.global_raw_names
                ]
            ).astype(jnp.float32)  # float32 (C_global,)
            margin_sums = jnp.concatenate(
                (jnp.sum(agent_margins, axis=0), global_margins)
            )  # float32 (C_agent + C_global,)
            return next_state, (jnp.sum(rewards), margin_sums)

        _, (step_rewards, step_margins) = jax.lax.scan(
            step,
            env_state,
            (step_keys, next_indices),
        )
        reward_sum = jnp.sum(step_rewards, dtype=jnp.float32)
        margin_sums = jnp.sum(step_margins, axis=0, dtype=jnp.float32)
        return reward_sum, margin_sums

    def _objective(
        self,
        action_logits: jax.Array,
        episode_batch: EpisodeBatch,
        key: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        reward_sum, margin_sums = self.rollout_totals(
            action_logits,
            episode_batch,
            key,
        )
        loss = (
            -self.reward_coefficient * reward_sum
            + jnp.dot(self.margin_coefficients, margin_sums)
        ).astype(jnp.float32)
        return loss, (reward_sum, margin_sums)

    def _update(
        self,
        learner_state: DifferentiableHEMSLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[DifferentiableHEMSLearnerState, TrainingMetrics]:
        next_key, objective_key = jax.random.split(learner_state.rng)
        (loss, (reward_sum, margin_sums)), gradients = jax.value_and_grad(
            self._objective,
            has_aux=True,
        )(learner_state.action_logits, episode_batch, objective_key)
        next_logits = (
            learner_state.action_logits - self.learning_rate * gradients
        ).astype(jnp.float32)
        next_state = learner_state.replace(
            action_logits=next_logits,
            rng=next_key,
            update_count=learner_state.update_count
            + jnp.asarray(1, dtype=jnp.int32),
        )
        values = jnp.concatenate(
            (jnp.stack((loss, reward_sum)), margin_sums)
        ).astype(jnp.float32)
        return next_state, TrainingMetrics(metric_values=values)

    def update(
        self,
        learner_state: DifferentiableHEMSLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[DifferentiableHEMSLearnerState, TrainingMetrics]:
        return self._compiled_update(learner_state, episode_batch)

    def build_policy(
        self,
        learner_state: DifferentiableHEMSLearnerState,
    ) -> DifferentiableHEMSPolicy:
        return DifferentiableHEMSPolicy(
            action_logits=learner_state.action_logits,
            agent_names=self.metadata.agent_names,
        )

    def export_policy(
        self,
        learner_state: DifferentiableHEMSLearnerState,
        metadata: EnvironmentMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError("Policy export metadata must match the learner environment.")
        return PolicyArtifact(
            algorithm=ALGORITHM_NAME,
            parameter_bytes=serialization.to_bytes(learner_state.action_logits),
            policy_config=DifferentiableHEMSPolicyConfig(),
        )


def _build_learner(config: TrainingConfig, env: Any) -> Learner:
    implementation = DifferentiableHEMSLearner(config, env)
    return Learner(
        total_updates=config.training_updates,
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
) -> DifferentiableHEMSPolicy:
    validate_capabilities(
        ALGORITHM_NAME,
        DIFFERENTIABLE_HEMS_CAPABILITIES,
        metadata,
    )
    if artifact.algorithm != ALGORITHM_NAME:
        raise ValueError(
            f"differentiable_hems cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(
        artifact.policy_config,
        DifferentiableHEMSPolicyConfig,
    ):
        raise TypeError(
            "differentiable_hems policy_config must be "
            "DifferentiableHEMSPolicyConfig."
        )
    template = jnp.zeros(
        (len(metadata.agent_names), metadata.action_specs[0].shape[0]),
        dtype=jnp.float32,
    )
    action_logits = serialization.from_bytes(template, artifact.parameter_bytes)
    return DifferentiableHEMSPolicy(
        action_logits=action_logits,
        agent_names=metadata.agent_names,
    )


def _decode_policy_config(
    type_name: str,
    fields: dict[str, Any],
) -> DifferentiableHEMSPolicyConfig:
    """Decode the parameter-free direct-gradient policy description."""
    expected = (
        f"{DifferentiableHEMSPolicyConfig.__module__}:"
        f"{DifferentiableHEMSPolicyConfig.__qualname__}"
    )
    if type_name != expected:
        raise ValueError(
            "Differentiable HEMS policy config type must be "
            f"{expected!r}, found {type_name!r}."
        )
    return DifferentiableHEMSPolicyConfig(**fields)


DIFFERENTIABLE_HEMS_DEFINITION = AlgorithmDefinition(
    name=ALGORITHM_NAME,
    config_class=TrainingConfig,
    capabilities=DIFFERENTIABLE_HEMS_CAPABILITIES,
    build_learner=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
)
