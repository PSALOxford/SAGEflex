"""Build-time bounds for environment observations, costs and constraints."""

from __future__ import annotations

import chex
import jax.numpy as jnp
import numpy as np

from sageflex.env_tools.numerics import (
    float32_ceiling,
    float32_reduction_upper_bound,
)


def _normalisation_denominator(minimum: chex.Array, maximum: chex.Array) -> np.ndarray:
    """Compute the float32 observation range with its fixed epsilon."""
    return np.add(
        np.subtract(
            np.asarray(maximum, dtype=np.float32),
            np.asarray(minimum, dtype=np.float32),
            dtype=np.float32,
        ),
        np.float32(1.0e-5),
        dtype=np.float32,
    )


def _owner_reduction_bounds(
    values: np.ndarray,
    owners: np.ndarray,
    num_agents: int,
    name: str,
) -> np.ndarray:
    """Return float32 ``(A,)`` arbitrary-order sum bounds by owner row."""
    return np.asarray(
        [
            float32_reduction_upper_bound(
                values[owners == agent_index],
                f"{name} for agent {agent_index}",
            )
            for agent_index in range(num_agents)
        ],
        dtype=np.float32,
    )


def initialize_network_numeric_bounds(env) -> None:
    """Set the network's output bounds from the configured injection ranges."""
    env.network_numeric_bounds = env.network.numeric_bounds(
        np.float32(env.network_net_load_abs_bound),
        np.float32(env.network_q_abs_bound),
    )


def initialize_observation_normalisation(env) -> None:
    """Create finite float32 denominators from the training ranges."""
    denominators: dict[str, np.ndarray] = {}
    for minimum, maximum, name in (
        (env.import_price_min, env.import_price_max, "import_price"),
        (env.export_price_min, env.export_price_max, "export_price"),
        (env.net_demand_min, env.net_demand_max, "net_demand"),
        (env.outdoor_temp_min, env.outdoor_temp_max, "outdoor_temp"),
    ):
        denominators[name] = _normalisation_denominator(
            minimum,
            maximum,
        )
    env.import_price_normalisation = jnp.asarray(
        denominators["import_price"], dtype=jnp.float32
    )
    env.export_price_normalisation = jnp.asarray(
        denominators["export_price"], dtype=jnp.float32
    )
    env.net_demand_normalisation = jnp.asarray(
        denominators["net_demand"], dtype=jnp.float32
    )
    env.outdoor_temp_normalisation = jnp.asarray(
        denominators["outdoor_temp"], dtype=jnp.float32
    )


def initialize_runtime_numeric_bounds(env) -> None:
    """Build the device-to-agent and network injection bounds."""
    passive_maximum_np = np.asarray(
        env.episode_provider.passive_net_max_abs_by_agent, dtype=np.float32
    )

    owners = np.asarray(env.device_to_agent, dtype=np.int32)
    # Runtime uses one device-to-owner scatter. Bound every passive and
    # controllable row separately so cancellation cannot hide overflow.
    device_net_load_maximum = _owner_reduction_bounds(
        env.net_load_power_bounds,
        owners,
        env.num_agents,
        "Maximum reachable agent net load",
    )
    controllable_mask = np.asarray(
        [
            env.device_specs_by_type[device_type].controllable
            for device_type in env.device_types_list
        ],
        dtype=np.bool_,
    )
    controllable_net_load_maximum = _owner_reduction_bounds(
        env.net_load_power_bounds[controllable_mask],
        owners[controllable_mask],
        env.num_agents,
        "Maximum controllable agent net load",
    )
    provider_net_load_maximum = np.asarray(
        [
            float32_reduction_upper_bound(
                np.asarray(
                    [
                        passive_maximum_np[agent_index],
                        controllable_net_load_maximum[agent_index],
                    ],
                    dtype=np.float32,
                ),
                f"Maximum provider-backed net load for agent {agent_index}",
            )
            for agent_index in range(env.num_agents)
        ],
        dtype=np.float32,
    )
    reachable_net_load = np.maximum(
        device_net_load_maximum,
        provider_net_load_maximum,
    ).astype(np.float32)
    initialize_agent_constraint_bounds(env, owners)

    initialize_network_power_bounds(env, reachable_net_load, owners)


def initialize_agent_constraint_bounds(
    env,
    owners: np.ndarray,
) -> None:
    """Bound each device-to-agent constraint reduction."""
    raw_constraint_maximum = np.zeros(
        (env.num_agents, env.num_agent_constraints), dtype=np.float32
    )
    normalised_constraint_maximum = np.zeros_like(raw_constraint_maximum)
    for constraint_index, constraint in enumerate(env.agent_constraint_specs):
        raw_constraint_maximum[:, constraint_index] = _owner_reduction_bounds(
            env.device_raw_constraint_bounds[:, constraint_index],
            owners,
            env.num_agents,
            f"Maximum raw {constraint.name!r} violation",
        )
        normalised_constraint_maximum[:, constraint_index] = _owner_reduction_bounds(
            env.device_normalised_constraint_bounds[:, constraint_index],
            owners,
            env.num_agents,
            f"Maximum normalised {constraint.name!r} violation",
        )
    env.raw_agent_constraint_violation_bounds = raw_constraint_maximum
    env.normalised_agent_constraint_violation_bounds = normalised_constraint_maximum


def initialize_network_power_bounds(
    env,
    reachable_net_load: np.ndarray,
    owners: np.ndarray,
) -> None:
    """Bound agent injections and their network-wide sums."""
    try:
        device_q_maximum = np.asarray(
            [
                float32_ceiling(
                    abs(float(q_over_p)) * float(net_load),
                    f"Maximum reactive-power contribution for device {index}",
                )
                for index, (q_over_p, net_load) in enumerate(
                    zip(
                        env.device_q_over_p_bounds,
                        env.net_load_power_bounds,
                        strict=True,
                    )
                )
            ],
            dtype=np.float32,
        )
    except ValueError as exc:
        raise ValueError(
            "Maximum per-device reactive-power contribution must remain "
            "finite in float32."
        ) from exc
    agent_q_maximum = _owner_reduction_bounds(
        device_q_maximum,
        owners,
        env.num_agents,
        "Maximum reachable agent reactive power",
    )
    network_wide_net_load = float32_reduction_upper_bound(
        reachable_net_load,
        "Maximum network-wide net load",
    )
    network_wide_q = float32_reduction_upper_bound(
        agent_q_maximum,
        "Maximum network-wide reactive power",
    )
    env.agent_net_load_abs_bounds = reachable_net_load
    env.agent_q_abs_bounds = agent_q_maximum
    env.network_net_load_abs_bound = network_wide_net_load
    env.network_q_abs_bound = network_wide_q
