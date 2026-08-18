"""Typed transition records and legacy EnvLogic callback compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import chex
import jax.numpy as jnp

from ..device_catalog import AGENT_SPEC, DEVICE_SPECS, AgentSpec, DeviceSpec
from ..networks.api import NetworkStep
from ..types import ConstraintValues, StepCosts


class NetworkStateUpdate(NamedTuple):
    """Network state written after one transition; every leaf is scalar float32."""

    substation_power: jnp.ndarray
    v_min_A: jnp.ndarray
    v_max_A: jnp.ndarray
    v_min_B: jnp.ndarray
    v_max_B: jnp.ndarray
    v_min_C: jnp.ndarray
    v_max_C: jnp.ndarray
    max_line_loading: jnp.ndarray


class NetworkOutput(NamedTuple):
    """Task interpretation of one typed network step."""

    network_step: NetworkStep
    state_update: NetworkStateUpdate
    voltage_observation: jnp.ndarray  # float32 (D,)
    normalised_constraints: dict[str, jnp.ndarray]  # scalar float32 values
    raw_constraints: dict[str, jnp.ndarray]  # scalar float32 values
    # Signed scalar margins use the same keys as their violation dictionaries.
    # Positive means violated; normalised values are learner-facing float32
    # optimization scales and need not have one shared physical unit.
    normalised_constraint_margins: dict[str, jnp.ndarray]
    raw_constraint_margins: dict[str, jnp.ndarray]
    constraint_applicability: dict[str, jnp.ndarray]  # scalar bool values
    telemetry: dict[str, jnp.ndarray]  # additional scalar/array diagnostics


class AccountingOutput(NamedTuple):
    """Legacy combined signal result retained for recorded EnvLogic callbacks."""

    rewards: jnp.ndarray  # float32 (A,)
    normalised_agent_costs: jnp.ndarray  # float32 (A,)
    raw_agent_costs: jnp.ndarray  # float32 (A,)
    normalised_agent_constraints: dict[str, jnp.ndarray]  # each float32 (A,)
    raw_agent_constraints: dict[str, jnp.ndarray]  # each float32 (A,)
    normalised_global_cost_extra: jnp.ndarray  # scalar float32
    raw_global_cost_extra: jnp.ndarray  # scalar float32
    normalised_global_constraints: dict[str, jnp.ndarray]  # scalar float32
    raw_global_constraints: dict[str, jnp.ndarray]  # scalar float32
    network_converged: jnp.ndarray  # bool scalar


class TransitionContext(NamedTuple):
    """Standard-pipeline intermediates retained only for telemetry."""

    key: chex.PRNGKey
    previous_state: Any
    actions: dict[str, chex.Array]
    device_step: Any
    agent_metrics: Any
    network_output: NetworkOutput
    next_profile_values: Any


class CoreTransition(NamedTuple):
    """Boundary-incomplete transition produced by ``env.transition()``.

    Custom transition logic owns task semantics and model outputs. The bound
    environment always advances ``next_state.t`` by exactly one and derives
    horizon truncation, discount, and the public
    :class:`~sageflex.envs.types.TimeStep` from the previous state. A custom
    hook therefore cannot bypass or accelerate the fixed episode boundary.
    """

    next_state: Any
    observations: dict[str, chex.Array]
    rewards: dict[str, chex.Array]
    costs: StepCosts
    constraints: ConstraintValues
    terminated: chex.Array  # bool scalar: task termination only
    telemetry_context: Any


@dataclass(frozen=True, slots=True)
class TelemetryField:
    """One named telemetry leaf with a fixed axis contract and physical unit."""

    name: str
    shape: tuple[int | str, ...]
    unit: str
    dtype: str = "float32"


def _standard_init_user_state(env: Any, key: chex.PRNGKey, state: Any) -> tuple:
    del env, key, state
    return ()


def _standard_update_user_state(
    env: Any,
    key: chex.PRNGKey,
    previous_state: Any,
    actions: dict[str, chex.Array],
    provisional_next_state: Any,
) -> Any:
    del env, key, actions, provisional_next_state
    return previous_state.user_state


def _standard_action_spaces(env: Any) -> dict[str, Any]:
    return env.define_action_spaces()


def _standard_map_actions(
    env: Any,
    actions: dict[str, chex.Array],
) -> jnp.ndarray:
    return env.apply_actions(actions)


def _standard_observation(
    env: Any,
    state: Any,
    voltage_observation: chex.Array,
) -> dict[str, chex.Array]:
    return env.observe(state, voltage_observation)


def _standard_network(
    env: Any,
    network_step: NetworkStep,
) -> NetworkOutput:
    return env.interpret_network_step(network_step)


def _standard_accounting(
    env: Any,
    previous_state: Any,
    actions: dict[str, chex.Array],
    device_step: Any,
    agent_metrics: Any,
    network_output: NetworkOutput,
    next_state: Any,
) -> AccountingOutput:
    return env.standard_accounting(
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_output,
        next_state,
    )


def _standard_termination(
    env: Any,
    previous_state: Any,
    next_state: Any,
    accounting: AccountingOutput,
) -> chex.Array:
    return env.termination(previous_state, next_state, accounting)


def _standard_transition(
    env: Any,
    key: chex.PRNGKey,
    state: Any,
    actions: dict[str, chex.Array],
    next_episode_step: Any,
) -> CoreTransition:
    return env.transition(key, state, actions, next_episode_step)


def _standard_telemetry_schema(env: Any) -> tuple[TelemetryField, ...]:
    return env.telemetry_schema()


def _standard_telemetry(
    env: Any,
    transition: CoreTransition,
) -> dict[str, chex.Array]:
    return env.telemetry(transition)


@dataclass(frozen=True, slots=True, eq=False)
class EnvLogic:
    """Static catalogue plus compatibility implementations for class hooks.

    New grid research should override ``GridEnv`` methods and may declare
    ``agent_spec``/``device_specs`` as class attributes. Existing configs may
    keep these values and replacement functions together here; functions
    expand while tracing and add no per-step dispatch.
    """

    agent_spec: AgentSpec
    device_specs: tuple[DeviceSpec, ...]
    init_user_state: Callable[..., Any]
    update_user_state: Callable[..., Any]
    action_spaces: Callable[..., dict[str, Any]]
    map_actions: Callable[..., jnp.ndarray]
    observation: Callable[..., dict[str, chex.Array]]
    network: Callable[..., NetworkOutput]
    accounting: Callable[..., AccountingOutput]
    termination: Callable[..., chex.Array]
    transition: Callable[..., CoreTransition]
    telemetry_schema: Callable[..., tuple[TelemetryField, ...]]
    telemetry: Callable[..., dict[str, chex.Array]]


DEFAULT_ENV_LOGIC = EnvLogic(
    agent_spec=AGENT_SPEC,
    device_specs=DEVICE_SPECS,
    init_user_state=_standard_init_user_state,
    update_user_state=_standard_update_user_state,
    action_spaces=_standard_action_spaces,
    map_actions=_standard_map_actions,
    observation=_standard_observation,
    network=_standard_network,
    accounting=_standard_accounting,
    termination=_standard_termination,
    transition=_standard_transition,
    telemetry_schema=_standard_telemetry_schema,
    telemetry=_standard_telemetry,
)
