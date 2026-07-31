"""SAGEflex environment interface validator.

Custom environments must satisfy the interface checked here.  Call
``validate_env`` after construction.
"""

from __future__ import annotations

from typing import Any


class EnvInterfaceError(ValueError):
    """Raised when an environment does not satisfy the SAGEflex interface."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fmt_missing(issues: list[str]) -> str:
    lines = "\n".join(f"  • {issue}" for issue in issues)
    return f"Environment failed SAGEflex interface validation:\n{lines}"


def _check_attr(env: Any, name: str, description: str, issues: list[str]) -> bool:
    if not hasattr(env, name):
        issues.append(f"Missing attribute '{name}': {description}")
        return False
    return True


def _check_callable(env: Any, name: str, signature: str, issues: list[str]) -> bool:
    if not callable(getattr(env, name, None)):
        issues.append(
            f"Missing or non-callable method '{name}': expected signature {signature}"
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Public validator
# ---------------------------------------------------------------------------

def validate_env(env: Any) -> None:
    """Validate that *env* satisfies the full SAGEflex interface.

    Raises ``EnvInterfaceError`` listing every violation with fix instructions.

    Required interface::

        env.agents                   # list[str]  — one name per agent
        env.num_agents               # int > 0
        env.action_spaces            # dict[str, Space]  — Space must have .shape
        env.reset(key, episode_step)  # -> (obs_dict, state)
        env.step_env(key, state, actions, next_episode_step)
                                       # -> (obs, state, rewards, dones, info)
        env.step_with_telemetry(...) # -> previous five outputs plus telemetry
        env.get_obs(state, voltage_observation)
                                     # -> dict[str, Array]
        env.environment_definition   # frozen component functions

        env.agent_constraint_names   # list[str]  — per-agent constraint keys
        env.global_constraint_names  # list[str]  — global constraint keys
        env.agent_constraint_denoms  # dict[str, float]  — one per agent_constraint_names

    No-constraint envs must still declare empty collections::

        self.agent_constraint_names  = []
        self.global_constraint_names = []
        self.agent_constraint_denoms = {}
    """
    issues: list[str] = []

    # --- agents ---
    if _check_attr(env, "agents", "list[str] — one string name per agent, e.g. ['agent_0', 'agent_1']", issues):
        agents = env.agents
        if not (hasattr(agents, "__iter__") and not isinstance(agents, str)):
            issues.append(
                "Attribute 'agents' must be an iterable of strings, not "
                f"{type(agents).__name__!r}.  Example: self.agents = ['agent_0', 'agent_1']"
            )
        elif not all(isinstance(a, str) for a in agents):
            issues.append(
                "All entries in 'agents' must be strings.  "
                "Example: self.agents = ['agent_0', 'agent_1']"
            )

    # --- num_agents ---
    if _check_attr(env, "num_agents", "int — total number of agents (must be > 0)", issues):
        if not isinstance(env.num_agents, int) or env.num_agents <= 0:
            issues.append(
                f"Attribute 'num_agents' must be a positive int, got {env.num_agents!r}.  "
                "Example: self.num_agents = len(self.agents)"
            )

    # --- action_spaces ---
    if _check_attr(
        env,
        "action_spaces",
        "dict[str, Space] — maps each agent name to its action Space (Space must have a .shape attribute)",
        issues,
    ):
        action_spaces = env.action_spaces
        if not isinstance(action_spaces, dict):
            issues.append(
                f"Attribute 'action_spaces' must be a dict, got {type(action_spaces).__name__!r}.  "
                "Example: self.action_spaces = {name: Box(low, high) for name in self.agents}"
            )
        else:
            for agent in getattr(env, "agents", []):
                if agent not in action_spaces:
                    issues.append(
                        f"'action_spaces' is missing an entry for agent {agent!r}.  "
                        "Every name in 'agents' must have a corresponding space."
                    )
                elif not hasattr(action_spaces[agent], "shape"):
                    issues.append(
                        f"action_spaces[{agent!r}] has no '.shape' attribute.  "
                        "Use a Space subclass from sageflex.jaxmarl_util.spaces (e.g. Box)."
                    )

    # --- required methods ---
    _check_callable(
        env, "reset",
        "(key: jax.Array, episode_step) -> (obs_dict: dict[str, Array], state)",
        issues,
    )
    _check_callable(
        env, "step_env",
        "(key: jax.Array, state, actions: dict[str, Array], next_episode_step) "
        "-> (obs, state, rewards, dones, info)",
        issues,
    )
    _check_callable(
        env,
        "step_with_telemetry",
        "(key, state, actions, next_episode_step) -> "
        "(obs, state, rewards, dones, info, telemetry)",
        issues,
    )
    _check_callable(
        env, "get_obs",
        "(state, voltage_observation) -> dict[str, Array]",
        issues,
    )

    if _check_attr(
        env,
        "environment_definition",
        "immutable EnvironmentDefinition containing the selected components",
        issues,
    ):
        definition = env.environment_definition
        component_names = (
            "init_user_state",
            "update_user_state",
            "action_spaces",
            "map_actions",
            "observation",
            "accounting",
            "termination",
            "transition",
            "telemetry_schema",
            "telemetry",
        )
        if not isinstance(getattr(definition, "device_specs", None), tuple):
            issues.append(
                "environment_definition.device_specs must be an explicit tuple."
            )
        for component_name in component_names:
            if not callable(getattr(definition, component_name, None)):
                issues.append(
                    "environment_definition."
                    f"{component_name} must be callable."
                )

    # --- agent_constraint_names ---
    has_acn = _check_attr(
        env,
        "agent_constraint_names",
        "list[str] — names of per-agent constraints.  Set to [] if none.",
        issues,
    )
    if has_acn:
        acn = env.agent_constraint_names
        if not (hasattr(acn, "__iter__") and not isinstance(acn, str)):
            issues.append(
                "'agent_constraint_names' must be an iterable of strings.  "
                "Example: self.agent_constraint_names = ['voltage', 'soc']"
            )
        elif not all(isinstance(n, str) for n in acn):
            issues.append("All entries in 'agent_constraint_names' must be strings.")

    # --- global_constraint_names ---
    _check_attr(
        env,
        "global_constraint_names",
        "list[str] — names of global constraints shared across agents.  Set to [] if none.",
        issues,
    )
    if hasattr(env, "global_constraint_names"):
        gcn = env.global_constraint_names
        if not (hasattr(gcn, "__iter__") and not isinstance(gcn, str)):
            issues.append(
                "'global_constraint_names' must be an iterable of strings.  "
                "Example: self.global_constraint_names = ['line_loading']"
            )

    # --- agent_constraint_denoms ---
    has_acd = _check_attr(
        env,
        "agent_constraint_denoms",
        (
            "dict[str, float] — normalisation denominator for each agent constraint.  "
            "Must have one entry per name in 'agent_constraint_names'.  "
            "Example: self.agent_constraint_denoms = {'voltage': 1.0, 'soc': 10.0}"
        ),
        issues,
    )
    if has_acd and has_acn:
        denoms = env.agent_constraint_denoms
        if not isinstance(denoms, dict):
            issues.append(
                f"'agent_constraint_denoms' must be a dict, got {type(denoms).__name__!r}.  "
                "Example: self.agent_constraint_denoms = {'voltage': 1.0}"
            )
        else:
            for name in env.agent_constraint_names:
                if name not in denoms:
                    issues.append(
                        f"'agent_constraint_denoms' is missing an entry for constraint {name!r}.  "
                        f"Add: self.agent_constraint_denoms[{name!r}] = <normalisation_value>"
                    )

    if issues:
        raise EnvInterfaceError(_fmt_missing(issues))
