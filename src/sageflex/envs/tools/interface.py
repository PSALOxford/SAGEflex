"""Small public protocol for SAGEflex-owned functional environments."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import chex
import jax
import numpy as np

from .differentiability import DifferentiabilitySignature
from .logic import EnvLogic
from ..types import ArraySpec, ConstraintValues, EnvState, StepCosts, TimeStep


class EnvInterfaceError(ValueError):
    """Raised when a built environment violates the public static contract."""


@runtime_checkable
class SAGEflexEnv(Protocol):
    """Runtime-checkable surface shared by trainers and evaluators."""

    agents: list[str]
    num_agents: int
    action_spaces: dict[str, Any]
    agent_constraint_names: list[str]
    global_constraint_names: list[str]
    agent_constraint_denoms: dict[str, float]
    env_logic: EnvLogic
    action_type: str
    differentiability_signature: DifferentiabilitySignature

    def reset(
        self,
        key: chex.PRNGKey,
        episode_step: Any,
    ) -> tuple[EnvState, TimeStep]: ...

    def reset_from_state(
        self,
        key: chex.PRNGKey,
        episode_step: Any,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[EnvState, TimeStep]: ...

    def step(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: Any,
    ) -> tuple[EnvState, TimeStep]: ...

    def step_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: Any,
    ) -> tuple[EnvState, TimeStep, dict[str, chex.Array]]: ...

    def action_spec(self) -> dict[str, ArraySpec]: ...

    def observation_spec(self) -> dict[str, ArraySpec]: ...

    def state_spec(self) -> Any: ...

    def time_step_spec(self) -> TimeStep: ...


_ENV_LOGIC_CALLBACKS = (
    "init_user_state",
    "update_user_state",
    "action_spaces",
    "map_actions",
    "observation",
    "network",
    "accounting",
    "termination",
    "transition",
    "telemetry_schema",
    "telemetry",
)


def _require_array_spec(
    value: Any,
    name: str,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: Any | None = None,
    ndim: int | None = None,
) -> ArraySpec:
    if not isinstance(value, ArraySpec):
        raise EnvInterfaceError(f"{name} must be an ArraySpec.")
    if any(type(size) is not int or size < 0 for size in value.shape):
        raise EnvInterfaceError(
            f"{name} shape must contain non-negative Python integers."
        )
    if shape is not None and value.shape != shape:
        raise EnvInterfaceError(
            f"{name} must have shape {shape}, got {value.shape}."
        )
    if ndim is not None and len(value.shape) != ndim:
        raise EnvInterfaceError(
            f"{name} must have rank {ndim}, got shape {value.shape}."
        )
    try:
        actual_dtype = np.dtype(value.dtype)
    except TypeError as exc:
        raise EnvInterfaceError(f"{name} has an invalid dtype.") from exc
    if dtype is not None and actual_dtype != np.dtype(dtype):
        raise EnvInterfaceError(
            f"{name} must have dtype {np.dtype(dtype)}, got {actual_dtype}."
        )
    return value


def _require_agent_specs(
    specs: Any,
    agents: list[str],
    name: str,
) -> dict[str, ArraySpec]:
    if not isinstance(specs, dict) or set(specs) != set(agents):
        raise EnvInterfaceError(f"{name} keys must match agents exactly.")
    for agent in agents:
        _require_array_spec(specs[agent], f"{name}[{agent!r}]")
    return specs


def _require_spec_tree(tree: Any, name: str) -> None:
    leaves = jax.tree.leaves(tree)
    if not leaves or any(not isinstance(leaf, ArraySpec) for leaf in leaves):
        raise EnvInterfaceError(
            f"{name} must be a non-empty PyTree with only ArraySpec leaves."
        )


def _validate_constraint_specs(
    constraints: Any,
    *,
    num_agents: int,
    agent_names: set[str],
    global_names: set[str],
) -> None:
    if not isinstance(constraints, ConstraintValues):
        raise EnvInterfaceError(
            "time_step_spec.constraints must be ConstraintValues."
        )

    normalised_agent_fields = (
        constraints.normalised_agent_violations,
        constraints.normalised_agent_margins,
        constraints.agent_applicability,
    )
    normalised_global_fields = (
        constraints.normalised_global_violations,
        constraints.normalised_global_margins,
        constraints.global_applicability,
    )
    if any(set(field) != agent_names for field in normalised_agent_fields):
        raise EnvInterfaceError(
            "Normalised agent constraint spec keys must match "
            "agent_constraint_names exactly."
        )
    if any(set(field) != global_names for field in normalised_global_fields):
        raise EnvInterfaceError(
            "Normalised global constraint spec keys must match "
            "global_constraint_names exactly."
        )
    if set(constraints.raw_agent_violations) != set(
        constraints.raw_agent_margins
    ):
        raise EnvInterfaceError(
            "Raw agent violation and margin spec keys must match."
        )
    if set(constraints.raw_global_violations) != set(
        constraints.raw_global_margins
    ):
        raise EnvInterfaceError(
            "Raw global violation and margin spec keys must match."
        )

    agent_float_fields = (
        constraints.normalised_agent_violations,
        constraints.raw_agent_violations,
        constraints.normalised_agent_margins,
        constraints.raw_agent_margins,
    )
    global_float_fields = (
        constraints.normalised_global_violations,
        constraints.raw_global_violations,
        constraints.normalised_global_margins,
        constraints.raw_global_margins,
    )
    for field in agent_float_fields:
        for name, spec in field.items():
            _require_array_spec(
                spec,
                f"agent constraint {name!r}",
                shape=(num_agents,),
                dtype=np.float32,
            )
    for field in global_float_fields:
        for name, spec in field.items():
            _require_array_spec(
                spec,
                f"global constraint {name!r}",
                shape=(),
                dtype=np.float32,
            )
    for name, spec in constraints.agent_applicability.items():
        _require_array_spec(
            spec,
            f"agent applicability {name!r}",
            shape=(num_agents,),
            dtype=np.bool_,
        )
    for name, spec in constraints.global_applicability.items():
        _require_array_spec(
            spec,
            f"global applicability {name!r}",
            shape=(),
            dtype=np.bool_,
        )


def _validate_output_specs(
    env: SAGEflexEnv,
    observation_specs: dict[str, ArraySpec],
    state_specs: Any,
    time_step_specs: Any,
) -> None:
    _require_spec_tree(state_specs, "state_spec")
    if not isinstance(state_specs, EnvState):
        raise EnvInterfaceError("state_spec must preserve an EnvState structure.")
    _require_array_spec(
        state_specs.t, "state_spec.t", shape=(), dtype=np.int32
    )

    _require_spec_tree(time_step_specs, "time_step_spec")
    if not isinstance(time_step_specs, TimeStep):
        raise EnvInterfaceError(
            "time_step_spec must preserve a TimeStep structure."
        )
    if time_step_specs.observations != observation_specs:
        raise EnvInterfaceError(
            "time_step_spec observations must match observation_spec exactly."
        )
    _require_array_spec(
        time_step_specs.global_observation,
        "time_step_spec.global_observation",
        shape=(sum(spec.shape[0] for spec in observation_specs.values()),),
        dtype=np.float32,
    )
    reward_specs = _require_agent_specs(
        time_step_specs.rewards, env.agents, "reward specs"
    )
    for agent, spec in reward_specs.items():
        _require_array_spec(
            spec,
            f"reward spec for {agent!r}",
            shape=(),
            dtype=np.float32,
        )
    for field_name in ("first", "terminated", "truncated"):
        _require_array_spec(
            getattr(time_step_specs, field_name),
            f"time_step_spec.{field_name}",
            shape=(),
            dtype=np.bool_,
        )
    _require_array_spec(
        time_step_specs.discount,
        "time_step_spec.discount",
        shape=(),
        dtype=np.float32,
    )

    costs = time_step_specs.costs
    if not isinstance(costs, StepCosts):
        raise EnvInterfaceError("time_step_spec.costs must be StepCosts.")
    for field_name in ("normalised_agent", "original_agent"):
        _require_array_spec(
            getattr(costs, field_name),
            f"time_step_spec.costs.{field_name}",
            shape=(env.num_agents,),
            dtype=np.float32,
        )
    for field_name in ("normalised_global_extra", "original_global_extra"):
        _require_array_spec(
            getattr(costs, field_name),
            f"time_step_spec.costs.{field_name}",
            shape=(),
            dtype=np.float32,
        )
    _validate_constraint_specs(
        time_step_specs.constraints,
        num_agents=env.num_agents,
        agent_names=set(env.agent_constraint_names),
        global_names=set(env.global_constraint_names),
    )


def validate_env(env: Any) -> None:
    """Validate one built environment before it enters a compiled runner."""
    if not isinstance(env, SAGEflexEnv):
        raise EnvInterfaceError(
            "Environment must implement the SAGEflexEnv reset/step/spec protocol."
        )

    agents = env.agents
    if (
        not isinstance(agents, list)
        or not agents
        or any(not isinstance(agent, str) or not agent for agent in agents)
        or len(set(agents)) != len(agents)
    ):
        raise EnvInterfaceError("agents must be a non-empty list of unique names.")
    if type(env.num_agents) is not int or env.num_agents != len(agents):
        raise EnvInterfaceError("num_agents must equal len(agents).")
    if env.action_type not in {"continuous", "discrete"}:
        raise EnvInterfaceError(
            "action_type must be exactly 'continuous' or 'discrete'."
        )
    if not isinstance(
        env.differentiability_signature,
        DifferentiabilitySignature,
    ):
        raise EnvInterfaceError(
            "differentiability_signature must be a DifferentiabilitySignature."
        )
    if not isinstance(env.action_spaces, dict) or set(env.action_spaces) != set(
        agents
    ):
        raise EnvInterfaceError("action_spaces must match agents exactly.")

    if not isinstance(env.env_logic, EnvLogic):
        raise EnvInterfaceError("env_logic must be an immutable EnvLogic.")
    invalid_callbacks = [
        name
        for name in _ENV_LOGIC_CALLBACKS
        if not callable(getattr(env.env_logic, name))
    ]
    if invalid_callbacks:
        raise EnvInterfaceError(
            f"EnvLogic callbacks must be callable: {invalid_callbacks}."
        )

    agent_constraints = env.agent_constraint_names
    global_constraints = env.global_constraint_names
    if (
        not isinstance(agent_constraints, list)
        or len(set(agent_constraints)) != len(agent_constraints)
        or any(not isinstance(name, str) or not name for name in agent_constraints)
    ):
        raise EnvInterfaceError(
            "agent_constraint_names must be a list of unique names."
        )
    if (
        not isinstance(global_constraints, list)
        or len(set(global_constraints)) != len(global_constraints)
        or any(not isinstance(name, str) or not name for name in global_constraints)
    ):
        raise EnvInterfaceError(
            "global_constraint_names must be a list of unique names."
        )
    if not isinstance(env.agent_constraint_denoms, dict) or set(
        env.agent_constraint_denoms
    ) != set(agent_constraints):
        raise EnvInterfaceError(
            "agent_constraint_denoms must match agent_constraint_names exactly."
        )

    action_specs = _require_agent_specs(
        env.action_spec(), agents, "action_spec"
    )
    for agent, spec in action_specs.items():
        space = env.action_spaces[agent]
        if not isinstance(getattr(space, "shape", None), tuple):
            raise EnvInterfaceError(
                f"Action space for {agent!r} must expose a tuple shape."
            )
        if not hasattr(space, "dtype"):
            raise EnvInterfaceError(
                f"Action space for {agent!r} must expose an explicit dtype."
            )
        expected = ArraySpec(
            shape=space.shape,
            dtype=np.dtype(space.dtype),
        )
        if spec != expected:
            raise EnvInterfaceError(
                f"action_spec[{agent!r}] must match its action space exactly."
            )

    observation_specs = _require_agent_specs(
        env.observation_spec(), agents, "observation_spec"
    )
    for agent, spec in observation_specs.items():
        _require_array_spec(
            spec,
            f"observation_spec[{agent!r}]",
            dtype=np.float32,
            ndim=1,
        )
    _validate_output_specs(
        env,
        observation_specs,
        env.state_spec(),
        env.time_step_spec(),
    )
