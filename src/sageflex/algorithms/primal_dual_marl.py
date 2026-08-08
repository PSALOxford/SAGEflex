"""Primal-dual PPO learner and inference policy."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization, struct
from flax.linen.initializers import constant, orthogonal

from sageflex.algorithms.api import (
    AlgorithmCapabilities,
    AlgorithmEntry,
    ControllerContext,
    EnvMetadata,
    EpisodeBatch,
    Learner,
    PolicyArtifact,
    PolicyInfo,
    TrackingMetrics,
    TrainMetrics,
    align_constraint_weights,
    build_env_metadata,
    validate_capabilities,
)
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.algorithms.util import (
    PPO_DIAGNOSTIC_METRICS,
    actions_to_env_dict,
    episode_next_time_indices,
    gaussian_entropy,
    gaussian_log_prob,
    masked_mean,
    sample_gaussian,
    select_env_rows,
    slice_episode_step,
    stack_agent_obs,
    zero_inactive_rows,
)
from sageflex.envs.tools.logic import DEFAULT_ENV_LOGIC

ALGORITHM_NAME = "primal_dual_marl"
POLICY_VARIANTS = ("ippo", "mappo_homo", "mappo_het")

PRIMAL_DUAL_CAPABILITIES = AlgorithmCapabilities(
    action_types=("continuous", "discrete"),
    observation_rank=1,
    action_rank=1,
    homogeneous_observations=True,
    homogeneous_actions=True,
    uses_global_observation=True,
    max_discrete_action_components=1,
    constraint_regimes=("hard",),
)

PRIMAL_DUAL_TRACKING_METRICS = TrackingMetrics(
    required=(
        "cost",
        "normalized_constraint_violation_mean",
        *PPO_DIAGNOSTIC_METRICS,
    ),
    optional=("policy_std_mean",),
)


@struct.dataclass
class PrimalDualLearnerState:
    """Complete primal, dual, optimizer, and RNG state for one learner."""

    params: Any  # Flax PyTree; independent actor parameters start with A
    opt_state: Any  # Optax PyTree matching params
    lambdas: jax.Array  # float32 (C,): one multiplier per constraint type
    rng: jax.Array  # uint32 (2,)
    update_count: jax.Array  # int32 scalar


@dataclass(frozen=True)
class TrainingConfig(BaseTrainingConfig):
    """Hyperparameters for the primal-dual MARL trainer.

    Inherits all fields from :class:`~sageflex.algorithms.config.BaseTrainingConfig`.
    """

    algorithm: str = ALGORITHM_NAME
    """Trainer identifier. Always ``"primal_dual_marl"``."""

    constraint_regime: str | None = "hard"
    """Primal-dual learning keeps hard constraints outside the cost objective."""

    policy_variant: str = "mappo_het"
    """Critic architecture — ``"ippo"`` (independent critics),
    ``"mappo_homo"`` (single shared global critic), or ``"mappo_het"``
    (shared-weight per-agent critic with device-type one-hot input)."""

    network_name: str = "ieee13"
    """Distribution network to load (e.g. ``"ieee13"``)."""

    # Override base defaults that differ for this trainer.
    num_agents: int = 10
    learning_rate: float = 5e-4
    ppo_epochs: int = 80
    test_prop: float = 0.2
    ent_coef: float = 0.005

    num_dual_iterations: int = 40
    """Number of outer loop iterations (dual variable updates). Each iteration
    runs ``primal_steps_per_dual`` inner primal steps before updating the
    multipliers."""

    primal_steps_per_dual: int = 30
    """Number of PPO rollout-and-update steps between each dual variable update."""

    constraint_lrs: dict = field(default_factory=dict)
    """Per-constraint dual variable learning rates, keyed by constraint name.
    Constraints absent from this dict (or with rate ``0.0``) have their
    multiplier frozen."""


@dataclass(frozen=True, slots=True)
class PrimalDualPolicyConfig:
    """Minimal static architecture needed to decode an inference artifact."""

    policy_variant: str
    init_log_std: float
    agent_type_signatures: tuple[str, ...]


def get_active_constraint_weights(config: TrainingConfig) -> dict:
    return dict(config.constraint_lrs)


def _validate_policy_variant(policy_variant: str) -> str:
    if not isinstance(policy_variant, str):
        raise TypeError("policy_variant must be a string.")
    if policy_variant not in POLICY_VARIANTS:
        raise ValueError(
            f"Unsupported policy_variant={policy_variant!r}. "
            f"Expected one of {POLICY_VARIANTS}."
        )
    return policy_variant


def _validate_policy_config(
    config: PrimalDualPolicyConfig,
    num_agents: int,
) -> PrimalDualPolicyConfig:
    """Validate every static field used to rebuild an inference policy."""
    policy_variant = _validate_policy_variant(config.policy_variant)
    log_std = np.asarray(config.init_log_std)
    if (
        log_std.shape
        or not np.issubdtype(log_std.dtype, np.number)
        or np.issubdtype(log_std.dtype, np.complexfloating)
    ):
        raise TypeError("init_log_std must be a real numeric scalar.")
    with np.errstate(over="ignore", invalid="ignore"):
        runtime_log_std = np.float32(log_std)
    if not np.isfinite(runtime_log_std):
        raise ValueError("init_log_std must remain finite in float32.")

    signatures = config.agent_type_signatures
    if (
        type(signatures) is not tuple
        or len(signatures) != num_agents
        or any(type(value) is not str or not value for value in signatures)
    ):
        raise ValueError(
            "agent_type_signatures must be an exact tuple containing one "
            "non-empty string per agent."
        )
    return PrimalDualPolicyConfig(
        policy_variant=policy_variant,
        init_log_std=float(runtime_log_std),
        agent_type_signatures=signatures,
    )


def _decode_policy_config(
    type_name: str,
    fields: dict[str, Any],
) -> PrimalDualPolicyConfig:
    """Decode JSON fields without consulting a mutable training config."""
    expected = (
        f"{PrimalDualPolicyConfig.__module__}:"
        f"{PrimalDualPolicyConfig.__qualname__}"
    )
    if type_name != expected:
        raise ValueError(
            "Primal-dual policy config type must be "
            f"{expected!r}, found {type_name!r}."
        )
    values = dict(fields)
    signatures = values.get("agent_type_signatures")
    if isinstance(signatures, list):
        values["agent_type_signatures"] = tuple(signatures)
    return PrimalDualPolicyConfig(**values)


# ==============================================================================
# Helper functions
# ==============================================================================


def make_critic_obs(
    local_observations,
    global_observation,
    policy_variant,
    device_type_one_hot=None,
):
    """Build the critic input without repeating global state in the environment.

    ``local_observations`` is float32 ``(A, *batch_shape, O)`` and
    ``global_observation`` is float32 ``(*batch_shape, S)``. Only the
    heterogeneous MAPPO critic expands global state and the type signature to
    agent-major arrays at its network boundary.
    """
    if policy_variant == "ippo":
        return local_observations
    if policy_variant == "mappo_homo":
        return global_observation
    if policy_variant == "mappo_het":
        if device_type_one_hot is None:
            raise ValueError("mappo_het requires device_type_one_hot.")
        num_agents = local_observations.shape[0]
        batch_shape = local_observations.shape[1:-1]
        if global_observation.shape[:-1] != batch_shape:
            raise ValueError(
                "Local and global observations must have the same batch shape."
            )
        global_by_agent = jnp.broadcast_to(
            global_observation[None, ...],
            (num_agents, *global_observation.shape),
        )
        type_shape = (
            (num_agents,)
            + (1,) * len(batch_shape)
            + (device_type_one_hot.shape[-1],)
        )
        type_by_agent = jnp.broadcast_to(
            device_type_one_hot.reshape(type_shape),
            (num_agents, *batch_shape, device_type_one_hot.shape[-1]),
        )
        return jnp.concatenate(
            (global_by_agent, local_observations, type_by_agent),
            axis=-1,
        )
    raise ValueError(
        f"Unsupported policy_variant={policy_variant!r}. "
        f"Expected one of {POLICY_VARIANTS}."
    )


def build_type_signature_one_hot(type_labels):
    label_to_id = {}
    label_order = []
    type_ids = []
    for label in type_labels:
        if label not in label_to_id:
            label_to_id[label] = len(label_order)
            label_order.append(label)
        type_ids.append(label_to_id[label])
    type_ids = jnp.asarray(type_ids, dtype=jnp.int32)
    return jax.nn.one_hot(type_ids, len(label_order), dtype=jnp.float32), tuple(
        label_order
    )


def sample_categorical(
    logits: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Sample categorical logits ``(*batch_shape, N)`` and their log-probs."""
    action = jax.random.categorical(key, logits).astype(jnp.int32)
    log_prob = jnp.take_along_axis(
        jax.nn.log_softmax(logits, axis=-1),
        action[..., None],
        axis=-1,
    ).squeeze(-1)
    return action, log_prob


def _flatten_batch_time(array: jax.Array, rollout_size: int) -> jax.Array:
    """Flatten float/bool ``(B, T, ...)`` rollout leaves to ``(B*T, ...)``."""
    return array.reshape((rollout_size,) + array.shape[2:])


# ==============================================================================
# Network architecture
# ==============================================================================


class Actor(nn.Module):
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, obs):
        a = nn.Dense(
            16,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(obs)
        a = nn.tanh(a)
        a = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(a)
        if self.action_type == "continuous":
            log_std = self.param(
                "log_std",
                nn.initializers.constant(self.init_log_std),
                (self.action_dim,),
                jnp.float32,
            )
            return a, log_std
        return a


class Critic(nn.Module):
    @nn.compact
    def __call__(self, obs):
        c = nn.Dense(
            64,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(obs)
        c = nn.tanh(c)
        c = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(c)
        return jnp.squeeze(c, axis=-1)


class MARLPolicy(nn.Module):
    num_agents: int
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0
    policy_variant: str = "ippo"

    @nn.compact
    def __call__(self, actor_obs_stack, critic_obs):
        vmapped_actor = nn.vmap(
            Actor,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=0,
            out_axes=0,
            axis_size=self.num_agents,
        )(
            action_dim=self.action_dim,
            action_type=self.action_type,
            init_log_std=self.init_log_std,
        )
        actor_out = vmapped_actor(actor_obs_stack)

        if self.policy_variant == "mappo_homo":
            value_global = Critic()(critic_obs)
            values = jnp.broadcast_to(
                value_global,
                (self.num_agents, *value_global.shape),
            )
        elif self.policy_variant == "mappo_het":
            shared_critic = nn.vmap(
                Critic,
                variable_axes={"params": None},
                split_rngs={"params": False},
                in_axes=0,
                out_axes=0,
                axis_size=self.num_agents,
            )()
            values = shared_critic(critic_obs)
        else:  # ippo
            vmapped_critic = nn.vmap(
                Critic,
                variable_axes={"params": 0},
                split_rngs={"params": True},
                in_axes=0,
                out_axes=0,
                axis_size=self.num_agents,
            )()
            values = vmapped_critic(critic_obs)

        if self.action_type == "continuous":
            action_means, log_stds = actor_out
            return action_means, values, log_stds
        return actor_out, values


def _agent_type_signatures(config: TrainingConfig) -> tuple[str, ...]:
    """Derive the static heterogeneous-critic labels from the environment config."""
    env_logic = config.env_kwargs.get("env_logic", DEFAULT_ENV_LOGIC)
    specs_by_type = {spec.type_name: spec for spec in env_logic.device_specs}
    return tuple(
        "+".join(
            device["type"]
            for device in agent["devices"]
            if specs_by_type[device["type"]].controllable
        )
        for agent in config.agent_configs
    )


def _policy_config(config: TrainingConfig) -> PrimalDualPolicyConfig:
    return _validate_policy_config(
        PrimalDualPolicyConfig(
            policy_variant=config.policy_variant,
            init_log_std=config.init_log_std,
            agent_type_signatures=_agent_type_signatures(config),
        ),
        len(config.agent_configs),
    )


def _build_policy_network(
    config: PrimalDualPolicyConfig,
    metadata: EnvMetadata,
) -> MARLPolicy:
    """Construct the actor-critic from validated artifact data and specs."""
    if metadata.action_type == "discrete":
        category_counts = {
            count
            for agent_counts in metadata.action_cardinalities
            for count in agent_counts
        }
        if len(category_counts) != 1:
            raise ValueError(
                "Primal-dual PPO requires one category count across all "
                f"discrete actions, got {metadata.action_cardinalities}."
            )
        action_dim = category_counts.pop()
    else:
        action_dim = metadata.action_specs[0].shape[0]
    return MARLPolicy(
        num_agents=len(metadata.agent_names),
        action_dim=action_dim,
        action_type=metadata.action_type,
        init_log_std=config.init_log_std,
        policy_variant=_validate_policy_variant(config.policy_variant),
    )


def _initial_parameters(
    model: MARLPolicy,
    metadata: EnvMetadata,
    policy_variant: str,
    device_type_one_hot: jax.Array,
    key: jax.Array,
) -> Any:
    """Initialise model parameters without resetting the environment."""
    local_observations = jnp.zeros(
        (len(metadata.agent_names), metadata.observation_specs[0].shape[0]),
        dtype=jnp.float32,
    )
    global_observation = jnp.zeros(
        metadata.global_observation_spec.shape,
        dtype=jnp.float32,
    )
    critic_observations = make_critic_obs(
        local_observations,
        global_observation,
        policy_variant,
        device_type_one_hot,
    )
    return model.init(key, local_observations, critic_observations)


# ==============================================================================
# Learner
# ==============================================================================


class PrimalDualLearner:
    """One explicit primal-dual PPO transition over caller-owned data."""

    def __init__(self, config: TrainingConfig, env: Any):
        self.config = config
        self.env = env
        self.metadata = build_env_metadata(env)
        validate_capabilities(
            ALGORITHM_NAME,
            PRIMAL_DUAL_CAPABILITIES,
            self.metadata,
        )

        if config.algorithm != ALGORITHM_NAME:
            raise ValueError(
                f"PrimalDualLearner expects algorithm={ALGORITHM_NAME!r}, "
                f"got {config.algorithm!r}."
            )
        self.policy_variant = _validate_policy_variant(config.policy_variant)
        if config.action_type != self.metadata.action_type:
            raise ValueError(
                "config.action_type must match the built environment: "
                f"{config.action_type!r} != {self.metadata.action_type!r}."
            )
        if type(config.episodes_per_batch) is not int or config.episodes_per_batch <= 0:
            raise ValueError("episodes_per_batch must be a positive integer.")
        if type(config.episode_length) is not int or config.episode_length <= 0:
            raise ValueError("episode_length must be a positive integer.")
        if config.episode_length != env.episode_length:
            raise ValueError(
                "config.episode_length must match the built environment: "
                f"{config.episode_length} != {env.episode_length}."
            )
        if type(config.ppo_epochs) is not int or config.ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be a positive integer.")
        rollout_size = config.episodes_per_batch * config.episode_length
        if (
            type(config.num_minibatches) is not int
            or config.num_minibatches <= 0
            or rollout_size % config.num_minibatches != 0
        ):
            raise ValueError(
                "num_minibatches must be a positive divisor of "
                "episodes_per_batch * episode_length."
            )
        if (
            type(config.num_dual_iterations) is not int
            or config.num_dual_iterations <= 0
        ):
            raise ValueError("num_dual_iterations must be a positive integer.")
        if (
            type(config.primal_steps_per_dual) is not int
            or config.primal_steps_per_dual <= 0
        ):
            raise ValueError("primal_steps_per_dual must be a positive integer.")

        self.action_type = self.metadata.action_type
        self.num_agents = len(self.metadata.agent_names)
        if type(config.num_agents) is not int or config.num_agents != self.num_agents:
            raise ValueError(
                "config.num_agents must match the built environment: "
                f"{config.num_agents!r} != {self.num_agents}."
            )
        self.agent_names = self.metadata.agent_names
        self.episode_length = config.episode_length
        self.global_obs_dim = self.metadata.global_observation_spec.shape[0]

        self.agent_type_signatures = tuple(env.agent_types_list)
        if len(self.agent_type_signatures) != self.num_agents:
            raise ValueError("env.agent_types_list must contain one label per agent.")
        self.policy_config = _validate_policy_config(
            PrimalDualPolicyConfig(
                policy_variant=self.policy_variant,
                init_log_std=config.init_log_std,
                agent_type_signatures=self.agent_type_signatures,
            ),
            self.num_agents,
        )
        self.device_type_one_hot, _ = build_type_signature_one_hot(
            self.policy_config.agent_type_signatures
        )

        # Unified constraint list: agent-level first, then global.
        # One dual variable per entry — no distinction in the lambda structure.
        self.agent_constraint_names: tuple[str, ...] = tuple(
            self.metadata.agent_constraint_names
        )
        self.global_constraint_names: tuple[str, ...] = tuple(
            self.metadata.global_constraint_names
        )
        self.n_agent_constraints = len(self.agent_constraint_names)
        self.n_global_constraints = len(self.global_constraint_names)
        self.all_constraint_names: tuple[str, ...] = (
            *self.agent_constraint_names,
            *self.global_constraint_names,
        )
        self.n_constraints = len(self.all_constraint_names)

        # Normalizer per constraint: device count for agent constraints, 1 for global.
        self.constraint_denoms = jnp.array(
            [env.agent_constraint_denoms[n] for n in self.agent_constraint_names]
            + [1.0] * self.n_global_constraints,
            dtype=jnp.float32,
        )

        self.lrs = jnp.array(
            align_constraint_weights(
                config.constraint_lrs,
                self.all_constraint_names,
                field_name="constraint_lrs",
            ),
            dtype=jnp.float32,
        )

        self.model = _build_policy_network(self.policy_config, self.metadata)

        self.tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=1e-5),
        )
        self.metric_names = (
            "cost",
            "normalized_constraint_violation_mean",
            "actor_loss",
            "critic_loss",
            "entropy",
            "ratio",
            "approx_kl",
            "clip_fraction",
            *(("policy_std_mean",) if self.action_type == "continuous" else ()),
            *(f"vio_{name}" for name in self.all_constraint_names),
            *(f"lam_{name}" for name in self.all_constraint_names),
        )
        self._compiled_learn_chunk = jax.jit(self._learn_chunk)

    def init(self, key: jax.Array) -> PrimalDualLearnerState:
        """Create all train state without reading profile data."""
        next_key, parameter_key = jax.random.split(key)
        params = _initial_parameters(
            self.model,
            self.metadata,
            self.policy_variant,
            self.device_type_one_hot,
            parameter_key,
        )
        lambdas = jnp.zeros((self.n_constraints,), dtype=jnp.float32)
        return PrimalDualLearnerState(
            params=params,
            opt_state=self.tx.init(params),
            lambdas=lambdas,
            rng=next_key,
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def _apply_model(self, params, local_observations, global_observation):
        critic_observation = make_critic_obs(
            local_observations,
            global_observation,
            self.policy_variant,
            self.device_type_one_hot,
        )
        return self.model.apply(
            params,
            local_observations,
            critic_observation,
        )

    def _collect_batch(self, params, rng_key, lambdas, episode_batch):
        """Collect one fixed-shape batch and mask rows after task termination.

        Runtime arrays use ``B`` environments, ``A`` agents, ``O`` local
        features, and one non-repeated ``S``-feature global observation.
        The scan remains length ``T`` for stable compilation; only the
        terminating transition is valid, and all later rows are fillers.
        """
        batch_size = int(self.config.episodes_per_batch)
        is_discrete = self.action_type == "discrete"
        batch_keys = jax.random.split(rng_key, batch_size)
        reset_and_scan_keys = jax.vmap(jax.random.split)(batch_keys)
        reset_keys = reset_and_scan_keys[:, 0]
        scan_keys = reset_and_scan_keys[:, 1]
        initial_steps = slice_episode_step(episode_batch, 0)
        states, time_steps = jax.vmap(self.env.reset)(reset_keys, initial_steps)
        # float32 (B, A, O) and float32 (B, S).
        local_observations = jnp.stack(
            [time_steps.observations[name] for name in self.agent_names],
            axis=1,
        )
        global_observations = time_steps.global_observation
        active = jnp.ones((batch_size,), dtype=jnp.bool_)

        # float32 (C_a,), (C_g,), and (C_a + C_g,).
        local_lambdas = lambdas[: self.n_agent_constraints]
        global_lambdas = lambdas[self.n_agent_constraints :]

        batched_model = jax.vmap(self._apply_model, in_axes=(None, 0, 0))

        def step_fn(carry, next_time_index):
            c_states, c_local_obs, c_global_obs, c_active, c_rngs = carry
            policy_local_obs = zero_inactive_rows(c_local_obs, c_active)
            policy_global_obs = zero_inactive_rows(c_global_obs, c_active)
            split_keys = jax.vmap(lambda key: jax.random.split(key, 3))(c_rngs)
            next_rngs = split_keys[:, 0]
            sample_rngs = split_keys[:, 1]
            step_keys = split_keys[:, 2]
            agent_keys = jax.vmap(
                lambda key: jax.random.split(key, self.num_agents)
            )(sample_rngs)

            if is_discrete:
                logits, values = batched_model(
                    params, policy_local_obs, policy_global_obs
                )
                actions, log_probs = jax.vmap(jax.vmap(sample_categorical))(
                    logits,
                    agent_keys,
                )
            else:
                action_means, values, log_stds = batched_model(
                    params,
                    policy_local_obs,
                    policy_global_obs,
                )
                actions, log_probs = jax.vmap(jax.vmap(sample_gaussian))(
                    action_means,
                    log_stds,
                    agent_keys,
                )
            values = zero_inactive_rows(values, c_active)
            actions = zero_inactive_rows(actions, c_active)
            log_probs = zero_inactive_rows(log_probs, c_active)
            env_actions = actions[..., None] if is_discrete else actions

            # Each leaf is (B, action_dim): float32 continuous commands or
            # int32 discrete-bin indices.
            actions_dict = {
                name: env_actions[:, agent_idx]
                for agent_idx, name in enumerate(self.agent_names)
            }
            next_episode_step = slice_episode_step(
                episode_batch,
                next_time_index,
            )
            candidate_states, candidate_steps = jax.vmap(self.env.step)(
                step_keys,
                c_states,
                actions_dict,
                next_episode_step,
            )

            # float32 (B, A), (B, A, C_a), and (B, C_g).
            base_rewards = jnp.stack(
                [candidate_steps.rewards[name] for name in self.agent_names],
                axis=1,
            )
            agent_violations = (
                jnp.stack(
                    [
                        jnp.where(
                            candidate_steps.constraints.agent_applicability[name],
                            candidate_steps.constraints.normalised_agent_violations[
                                name
                            ],
                            jnp.float32(0.0),
                        )
                        for name in self.agent_constraint_names
                    ],
                    axis=-1,
                )
                if self.agent_constraint_names
                else jnp.zeros(
                    (batch_size, self.num_agents, 0),
                    dtype=jnp.float32,
                )
            )
            global_violations = (
                jnp.stack(
                    [
                        jnp.where(
                            candidate_steps.constraints.global_applicability[name],
                            candidate_steps.constraints.normalised_global_violations[
                                name
                            ],
                            jnp.float32(0.0),
                        )
                        for name in self.global_constraint_names
                    ],
                    axis=-1,
                )
                if self.global_constraint_names
                else jnp.zeros((batch_size, 0), dtype=jnp.float32)
            )
            # float32 (B, C_a + C_g): one dual signal per constraint type.
            all_violations = jnp.concatenate(
                (
                    jnp.sum(agent_violations, axis=1),
                    global_violations,
                ),
                axis=-1,
            )

            if self.policy_variant == "mappo_homo":
                shared_rewards = (
                    jnp.mean(base_rewards, axis=1)
                    - (jnp.sum(agent_violations, axis=1) @ local_lambdas)
                    / self.num_agents
                    / 1000.0
                    - (global_violations @ global_lambdas) / 1000.0
                )
                shaped_rewards = jnp.broadcast_to(
                    shared_rewards[:, None],
                    (batch_size, self.num_agents),
                )
            else:
                shaped_rewards = base_rewards - (
                    agent_violations @ local_lambdas
                    + (global_violations @ global_lambdas)[:, None]
                ) / 1000.0

            # The terminal transition is valid. Rows after it contribute zero
            # to rewards, GAE, PPO losses, KPIs, and dual updates.
            valid = c_active
            shaped_rewards = jnp.where(valid[:, None], shaped_rewards, 0.0)
            shaped_rewards = jax.lax.stop_gradient(shaped_rewards)
            discounts = jnp.where(valid, candidate_steps.discount, 0.0)
            total_costs = jnp.where(
                valid,
                jnp.sum(candidate_steps.costs.original_agent, axis=1)
                + candidate_steps.costs.original_global_extra,
                0.0,
            )
            all_violations = jnp.where(
                valid[:, None],
                all_violations,
                0.0,
            )

            candidate_local_obs = jnp.stack(
                [
                    candidate_steps.observations[name]
                    for name in self.agent_names
                ],
                axis=1,
            )
            ended = candidate_steps.terminated | candidate_steps.truncated
            continuing = c_active & ~ended
            next_states = select_env_rows(c_active, candidate_states, c_states)
            next_local_obs = select_env_rows(
                continuing,
                candidate_local_obs,
                c_local_obs,
            )
            next_global_obs = select_env_rows(
                continuing,
                candidate_steps.global_observation,
                c_global_obs,
            )

            transition = (
                policy_local_obs,
                policy_global_obs,
                actions,
                log_probs,
                shaped_rewards,
                values,
                discounts,
                valid,
            )
            step_metrics = {
                "total_cost_GBP": total_costs,
                "all_vio": all_violations,
            }
            next_carry = (
                next_states,
                next_local_obs,
                next_global_obs,
                continuing,
                next_rngs,
            )
            return next_carry, (transition, step_metrics)

        next_time_indices = episode_next_time_indices(
            num_steps=self.episode_length,
            episode_length=self.episode_length,
        )
        carry = (states, local_observations, global_observations, active, scan_keys)
        final_carry, (transitions, step_metrics) = jax.lax.scan(
            step_fn,
            carry,
            next_time_indices,
        )
        _, final_local_obs, final_global_obs, final_active, _ = final_carry

        final_local_policy_obs = zero_inactive_rows(
            final_local_obs, final_active
        )
        final_global_policy_obs = zero_inactive_rows(
            final_global_obs, final_active
        )

        final_model_output = batched_model(
            params,
            final_local_policy_obs,
            final_global_policy_obs,
        )
        final_values = zero_inactive_rows(final_model_output[1], final_active)

        # Convert scan-major arrays from (T, B, ...) to (B, T, ...).
        transitions = jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), transitions)
        step_metrics = jax.tree.map(
            lambda value: jnp.swapaxes(value, 0, 1),
            step_metrics,
        )
        (
            local_obs_traj,
            global_obs_traj,
            actions_traj,
            log_probs_traj,
            rewards_traj,
            values_traj,
            discounts_traj,
            valid_traj,
        ) = transitions
        return (
            local_obs_traj,
            global_obs_traj,
            actions_traj,
            log_probs_traj,
            rewards_traj,
            values_traj,
            discounts_traj,
            valid_traj,
            final_values,
            step_metrics,
        )

    def _compute_gae(self, rewards, values, discounts, valid, final_values):
        config = self.config

        def _per_agent_gae(agent_rewards, agent_values, agent_final_val):
            def _get_advantages(gae_and_next_value, t_data):
                gae, next_value = gae_and_next_value
                reward, value, discount, is_valid = t_data
                # Select terminal/filler branches before multiplying so a
                # zero discount cannot carry a non-finite value into GAE.
                safe_discount = jnp.where(is_valid, discount, 0.0)
                continuing = jnp.logical_and(
                    is_valid, safe_discount != 0.0
                )
                bootstrap_value = jnp.where(continuing, next_value, 0.0)
                continuation_gae = jnp.where(continuing, gae, 0.0)
                safe_value = jnp.where(is_valid, value, 0.0)
                safe_reward = jnp.where(is_valid, reward, 0.0)
                delta = (
                    safe_reward
                    + config.gamma * safe_discount * bootstrap_value
                    - safe_value
                )
                gae = jnp.where(
                    is_valid,
                    delta
                    + config.gamma
                    * config.gae_lambda
                    * safe_discount
                    * continuation_gae,
                    0.0,
                )
                return (gae, safe_value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(agent_final_val, dtype=jnp.float32), agent_final_val),
                (agent_rewards, agent_values, discounts, valid),
                reverse=True,
                unroll=8,
            )
            safe_values = jnp.where(valid, agent_values, 0.0)
            targets = jnp.where(valid, advantages + safe_values, 0.0)
            return advantages, targets

        return jax.vmap(_per_agent_gae, in_axes=(1, 1, 0), out_axes=(1, 1))(
            rewards, values, final_values
        )

    def _ppo_update_epochs(
        self,
        params,
        opt_state,
        rng_key,
        local_obs_flat,
        global_obs_flat,
        actions_flat,
        old_log_probs_flat,
        advantages_flat,
        targets_flat,
        old_values_flat,
        valid_flat,
    ):
        config = self.config
        is_discrete = self.action_type == "discrete"
        batch_size_total = local_obs_flat.shape[0]
        num_minibatches = int(config.num_minibatches)
        if num_minibatches <= 0:
            raise ValueError("num_minibatches must be a positive integer.")
        if num_minibatches > batch_size_total:
            raise ValueError(
                "num_minibatches cannot exceed the flattened rollout size."
            )
        if batch_size_total % num_minibatches != 0:
            raise ValueError(
                "episodes_per_batch * num_envstep_per_update must be "
                "divisible by num_minibatches."
            )
        minibatch_size = batch_size_total // num_minibatches

        def _loss_fn(
            p,
            local_obs_mb,
            global_obs_mb,
            act_mb,
            old_lp_mb,
            adv_mb,
            tgt_mb,
            old_val_mb,
            valid_mb,
        ):
            batched_apply = jax.vmap(self._apply_model, in_axes=(None, 0, 0))
            if is_discrete:
                logits, values = batched_apply(p, local_obs_mb, global_obs_mb)

                def _lp_ent(logit, action):
                    log_softmax = jax.nn.log_softmax(logit)
                    log_prob = log_softmax[action]
                    entropy = -jnp.sum(jax.nn.softmax(logit) * log_softmax)
                    return log_prob, entropy

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(logits, act_mb)
            else:
                action_means, values, log_stds = batched_apply(
                    p,
                    local_obs_mb,
                    global_obs_mb,
                )

                def _lp_ent(mean, log_std, action):
                    return (
                        gaussian_log_prob(action, mean, log_std),
                        gaussian_entropy(log_std),
                    )

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(
                    action_means, log_stds, act_mb
                )

            valid_by_agent = valid_mb[:, None]
            log_prob_delta = jnp.where(
                valid_by_agent,
                log_probs - old_lp_mb,
                0.0,
            )
            ratio = jnp.exp(log_prob_delta)
            approx_kl = masked_mean(
                (ratio - 1.0) - log_prob_delta,
                valid_mb,
            )
            clip_fraction = masked_mean(
                (jnp.abs(ratio - 1.0) > config.clip_eps).astype(jnp.float32),
                valid_mb,
            )
            policy_std_mean = (
                masked_mean(jnp.exp(log_stds), valid_mb)
                if not is_discrete
                else jnp.asarray(0.0, dtype=jnp.float32)
            )
            if self.policy_variant == "mappo_homo":
                adv_mean = masked_mean(adv_mb, valid_mb)
                adv_variance = masked_mean(
                    jnp.square(adv_mb - adv_mean),
                    valid_mb,
                )
            else:
                adv_mean = jax.vmap(
                    lambda agent_adv: masked_mean(agent_adv, valid_mb),
                    in_axes=1,
                )(adv_mb)
                adv_variance = jax.vmap(
                    lambda agent_adv, mean: masked_mean(
                        jnp.square(agent_adv - mean),
                        valid_mb,
                    ),
                    in_axes=(1, 0),
                )(adv_mb, adv_mean)
            normalised_advantages = jnp.where(
                valid_by_agent,
                (adv_mb - adv_mean) / (jnp.sqrt(adv_variance) + 1e-8),
                0.0,
            )

            loss_a1 = ratio * normalised_advantages
            loss_a2 = (
                jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                * normalised_advantages
            )
            loss_actor = -masked_mean(jnp.minimum(loss_a1, loss_a2), valid_mb)

            value_pred_clipped = old_val_mb + (values - old_val_mb).clip(
                -config.clip_eps, config.clip_eps
            )
            value_loss = 0.5 * masked_mean(
                jnp.maximum(
                    jnp.square(values - tgt_mb),
                    jnp.square(value_pred_clipped - tgt_mb),
                ),
                valid_mb,
            )
            entropy = masked_mean(entropies, valid_mb)
            mean_ratio = masked_mean(ratio, valid_mb)
            total_loss = (
                loss_actor + config.vf_coef * value_loss - config.ent_coef * entropy
            )
            return total_loss, (
                loss_actor,
                value_loss,
                entropy,
                mean_ratio,
                approx_kl,
                clip_fraction,
                policy_std_mean,
            )

        def _update_minibatch(carry, minibatch):
            (
                local_obs_mb,
                global_obs_mb,
                act_mb,
                old_lp_mb,
                adv_mb,
                tgt_mb,
                old_val_mb,
                valid_mb,
            ) = minibatch

            def apply_update(current):
                params_inner, opt_state_inner = current
                (total_loss, aux), grads = jax.value_and_grad(
                    _loss_fn, has_aux=True
                )(
                    params_inner,
                    local_obs_mb,
                    global_obs_mb,
                    act_mb,
                    old_lp_mb,
                    adv_mb,
                    tgt_mb,
                    old_val_mb,
                    valid_mb,
                )
                updates, next_opt_state = self.tx.update(
                    grads, opt_state_inner, params_inner
                )
                next_params = optax.apply_updates(params_inner, updates)
                return (next_params, next_opt_state), (
                    total_loss,
                    *aux,
                    jnp.asarray(1.0, dtype=jnp.float32),
                )

            def skip_update(current):
                zero = jnp.asarray(0.0, dtype=jnp.float32)
                return current, (zero,) * 9

            return jax.lax.cond(
                jnp.any(valid_mb),
                apply_update,
                skip_update,
                carry,
            )

        def _update_epoch(carry, epoch_rng):
            params_inner, opt_state_inner = carry
            permutation = jax.random.permutation(epoch_rng, batch_size_total)

            def _shuffle_and_split(x):
                return x[permutation].reshape(
                    (num_minibatches, minibatch_size) + x.shape[1:]
                )

            minibatches = tuple(
                _shuffle_and_split(x)
                for x in (
                    local_obs_flat,
                    global_obs_flat,
                    actions_flat,
                    old_log_probs_flat,
                    advantages_flat,
                    targets_flat,
                    old_values_flat,
                    valid_flat,
                )
            )
            (params_inner, opt_state_inner), mb_metrics = jax.lax.scan(
                _update_minibatch, (params_inner, opt_state_inner), minibatches
            )
            valid_minibatches = mb_metrics[-1]
            metrics = tuple(
                masked_mean(values, valid_minibatches)
                for values in mb_metrics[:-1]
            )
            return (params_inner, opt_state_inner), metrics

        epoch_rngs = jax.random.split(rng_key, config.ppo_epochs)
        (final_params, final_opt_state), epoch_metrics = jax.lax.scan(
            _update_epoch, (params, opt_state), epoch_rngs
        )
        last = jax.tree_util.tree_map(lambda x: x[-1], epoch_metrics)
        (
            total_loss,
            actor_loss,
            critic_loss,
            entropy,
            ratio,
            approx_kl,
            clip_fraction,
            policy_std_mean,
        ) = last
        return (
            final_params,
            final_opt_state,
            total_loss,
            actor_loss,
            critic_loss,
            entropy,
            ratio,
            approx_kl,
            clip_fraction,
            policy_std_mean,
        )

    def _dual_update_step(self, lambdas, mean_vios):
        """Apply projected ascent: lambda = max(0, lambda + lr * violation)."""
        return jnp.maximum(0.0, lambdas + self.lrs * mean_vios)

    def _batch_gae(self, rewards, values, discounts, valid, final_values):
        return jax.vmap(self._compute_gae)(
            rewards,
            values,
            discounts,
            valid,
            final_values,
        )

    def learn_chunk(
        self,
        learner_state: PrimalDualLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[PrimalDualLearnerState, TrainMetrics]:
        """Run one rollout, PPO update, and scheduled dual update in one JIT."""
        return self._compiled_learn_chunk(learner_state, episode_batch)

    def _learn_chunk(
        self,
        learner_state: PrimalDualLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[PrimalDualLearnerState, TrainMetrics]:
        rng_after_rollout, rollout_rng = jax.random.split(learner_state.rng)
        next_rng, update_rng = jax.random.split(rng_after_rollout)
        (
            local_observations,
            global_observations,
            actions,
            log_probs,
            rewards,
            values,
            discounts,
            valid,
            final_values,
            step_metrics,
        ) = self._collect_batch(
            learner_state.params,
            rollout_rng,
            learner_state.lambdas,
            episode_batch,
        )

        # float32 (B, T) and float32 (B, T, C).
        cost_trajectory = step_metrics["total_cost_GBP"]
        violation_trajectory = step_metrics["all_vio"]
        valid_float = valid.astype(jnp.float32)
        mean_cost = jnp.mean(jnp.sum(cost_trajectory * valid_float, axis=1))
        mean_violations = jnp.mean(
            jnp.sum(
                violation_trajectory * valid_float[..., None],
                axis=1,
            ),
            axis=0,
        ) / self.constraint_denoms  # float32 (C,)

        advantages, targets = self._batch_gae(
            rewards,
            values,
            discounts,
            valid,
            final_values,
        )
        rollout_size = self.config.episodes_per_batch * self.episode_length

        (
            params,
            opt_state,
            _,
            actor_loss,
            critic_loss,
            entropy,
            ratio,
            approx_kl,
            clip_fraction,
            policy_std_mean,
        ) = self._ppo_update_epochs(
            learner_state.params,
            learner_state.opt_state,
            update_rng,
            _flatten_batch_time(local_observations, rollout_size),
            _flatten_batch_time(global_observations, rollout_size),
            _flatten_batch_time(actions, rollout_size),
            _flatten_batch_time(log_probs, rollout_size),
            _flatten_batch_time(advantages, rollout_size),
            _flatten_batch_time(targets, rollout_size),
            _flatten_batch_time(values, rollout_size),
            valid.reshape((rollout_size,)),
        )

        update_count = learner_state.update_count + jnp.asarray(1, dtype=jnp.int32)
        completes_dual_cycle = (
            update_count % self.config.primal_steps_per_dual == 0
        )
        next_lambdas = jax.lax.cond(
            completes_dual_cycle,
            lambda current: self._dual_update_step(current, mean_violations),
            lambda current: current,
            learner_state.lambdas,
        )
        next_state = learner_state.replace(
            params=params,
            opt_state=opt_state,
            lambdas=next_lambdas,
            rng=next_rng,
            update_count=update_count,
        )
        learning_metrics = (
            actor_loss,
            critic_loss,
            entropy,
            ratio,
            approx_kl,
            clip_fraction,
            *((policy_std_mean,) if self.action_type == "continuous" else ()),
        )
        base_metrics = jnp.stack(
            (
                mean_cost,
                jnp.sum(mean_violations),
                *learning_metrics,
            ),
            dtype=jnp.float32,
        )
        metrics = jnp.concatenate(
            (base_metrics, mean_violations, learner_state.lambdas)
        )
        return next_state, TrainMetrics(values=metrics)

    def make_policy(
        self,
        learner_state: PrimalDualLearnerState,
    ) -> "PrimalDualInferencePolicy":
        return PrimalDualInferencePolicy(
            parameters=learner_state.params,
            network=self.model,
            metadata=self.metadata,
            policy_variant=self.policy_variant,
            device_type_one_hot=self.device_type_one_hot,
        )

    def export_policy(
        self,
        learner_state: PrimalDualLearnerState,
        metadata: EnvMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError(
                "Policy export metadata must match the learner environment."
            )
        return PolicyArtifact(
            algorithm=ALGORITHM_NAME,
            payload=serialization.to_bytes(learner_state.params),
            policy_config=self.policy_config,
        )


@struct.dataclass
class PrimalDualInferencePolicy:
    """Feed-forward constrained MARL controller without optimizer state."""

    parameters: Any
    network: MARLPolicy = struct.field(pytree_node=False)
    metadata: EnvMetadata = struct.field(pytree_node=False)
    policy_variant: str = struct.field(pytree_node=False)
    device_type_one_hot: jax.Array  # float32 (A, K)
    info_names: ClassVar[tuple[str, ...]] = ("value", "log_prob")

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
        time_step: Any,
        key: jax.Array,
        *,
        deterministic: bool,
    ) -> tuple[dict[str, jax.Array], tuple[()], PolicyInfo]:
        local_observations = stack_agent_obs(
            time_step.observations,
            self.metadata.agent_names,
        )
        critic_observations = make_critic_obs(
            local_observations,
            time_step.global_observation,
            self.policy_variant,
            self.device_type_one_hot,
        )
        policy_output = self.network.apply(
            self.parameters,
            local_observations,
            critic_observations,
        )

        if self.metadata.action_type == "continuous":
            action_means, values, log_stds = policy_output
            if deterministic:
                actions = jnp.clip(action_means, -1.0, 1.0)
                log_probs = jax.vmap(gaussian_log_prob)(
                    actions,
                    action_means,
                    log_stds,
                )
            else:
                agent_keys = jax.random.split(key, len(self.metadata.agent_names))
                actions, log_probs = jax.vmap(sample_gaussian)(
                    action_means,
                    log_stds,
                    agent_keys,
                )
        else:
            logits, values = policy_output
            if deterministic:
                actions = jnp.argmax(logits, axis=-1).astype(jnp.int32)
                log_probs = jnp.take_along_axis(
                    jax.nn.log_softmax(logits),
                    actions[..., None],
                    axis=-1,
                ).squeeze(-1)
            else:
                agent_keys = jax.random.split(key, len(self.metadata.agent_names))
                actions, log_probs = jax.vmap(sample_categorical)(
                    logits,
                    agent_keys,
                )
            actions = actions[..., None]

        info = PolicyInfo(
            values=jnp.stack((values, log_probs), axis=-1).astype(jnp.float32)
        )
        return (
            actions_to_env_dict(self.metadata.agent_names, actions),
            policy_state,
            info,
        )


def _build_learner(config: TrainingConfig, env: Any) -> Learner:
    implementation = PrimalDualLearner(config, env)
    return Learner(
        num_updates=config.num_dual_iterations * config.primal_steps_per_dual,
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
) -> PrimalDualInferencePolicy:
    validate_capabilities(
        ALGORITHM_NAME,
        PRIMAL_DUAL_CAPABILITIES,
        metadata,
    )
    if artifact.algorithm != ALGORITHM_NAME:
        raise ValueError(
            f"Primal-dual PPO cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, PrimalDualPolicyConfig):
        raise TypeError(
            "Primal-dual artifact policy_config must be PrimalDualPolicyConfig."
        )

    policy_config = _validate_policy_config(
        artifact.policy_config,
        len(metadata.agent_names),
    )
    device_type_one_hot, _ = build_type_signature_one_hot(
        policy_config.agent_type_signatures
    )
    network = _build_policy_network(policy_config, metadata)
    template = _initial_parameters(
        network,
        metadata,
        policy_config.policy_variant,
        device_type_one_hot,
        jax.random.PRNGKey(0),
    )
    parameters = serialization.from_bytes(template, artifact.payload)
    return PrimalDualInferencePolicy(
        parameters=parameters,
        network=network,
        metadata=metadata,
        policy_variant=policy_config.policy_variant,
        device_type_one_hot=device_type_one_hot,
    )


PRIMAL_DUAL_ENTRY = AlgorithmEntry(
    name=ALGORITHM_NAME,
    config_type=TrainingConfig,
    capabilities=PRIMAL_DUAL_CAPABILITIES,
    build=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    tracking_metrics=PRIMAL_DUAL_TRACKING_METRICS,
)
