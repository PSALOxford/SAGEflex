"""Build-time bounds for environment observations, costs and constraints."""

from __future__ import annotations

import chex
import jax.numpy as jnp
import numpy as np

from sageflex.env_tools.numerics import float32_reduction_upper_bound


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
    owner_order: np.ndarray,
    owner_counts: np.ndarray,
) -> np.ndarray:
    """Bound owner sums, preserving trailing columns and the gamma_n rule."""
    sums = np.zeros((len(owner_counts), *values.shape[1:]), dtype=np.float64)
    nonempty = np.flatnonzero(owner_counts)
    if len(nonempty):
        starts = np.r_[0, np.cumsum(owner_counts[nonempty])[:-1]]
        sums[nonempty] = np.add.reduceat(
            values[owner_order].astype(np.float64), starts, axis=0
        )
    additions = np.maximum(owner_counts - 1, 0).reshape(
        (-1,) + (1,) * (values.ndim - 1)
    )
    denominator = np.float32(1.0) - additions.astype(np.float32) * (
        np.finfo(np.float32).eps / 2.0
    )
    # Match the scalar formula's NumPy float32 promotion before division.
    upper = sums.astype(np.float32) / denominator
    rounded = np.nextafter(upper, np.float32(np.inf))
    return np.where(sums == 0.0, np.float32(0.0), rounded)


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
    owner_order = np.argsort(owners, kind="stable")
    owner_counts = np.bincount(owners, minlength=env.num_agents)
    # Runtime uses one device-to-owner scatter. Bound every passive and
    # controllable row separately so cancellation cannot hide overflow.
    device_net_load_maximum = _owner_reduction_bounds(
        env.net_load_power_bounds,
        owner_order,
        owner_counts,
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
        np.argsort(owners[controllable_mask], kind="stable"),
        np.bincount(owners[controllable_mask], minlength=env.num_agents),
    )
    provider_sum = passive_maximum_np.astype(np.float64) + controllable_net_load_maximum
    provider_net_load_maximum = np.where(
        provider_sum == 0.0,
        np.float32(0.0),
        np.nextafter(
            provider_sum.astype(np.float32)
            / (np.float32(1.0) - np.finfo(np.float32).eps / 2.0),
            np.float32(np.inf),
        ),
    )
    reachable_net_load = np.maximum(
        device_net_load_maximum,
        provider_net_load_maximum,
    ).astype(np.float32)
    initialize_agent_constraint_bounds(env, owner_order, owner_counts)

    initialize_network_power_bounds(env, reachable_net_load, owner_order, owner_counts)


def initialize_agent_constraint_bounds(
    env,
    owner_order: np.ndarray,
    owner_counts: np.ndarray,
) -> None:
    """Bound each device-to-agent constraint reduction."""
    env.raw_agent_constraint_violation_bounds = _owner_reduction_bounds(
        env.device_raw_constraint_bounds, owner_order, owner_counts
    )
    env.normalised_agent_constraint_violation_bounds = _owner_reduction_bounds(
        env.device_normalised_constraint_bounds, owner_order, owner_counts
    )


def initialize_network_power_bounds(
    env,
    reachable_net_load: np.ndarray,
    owner_order: np.ndarray,
    owner_counts: np.ndarray,
) -> None:
    """Bound agent injections and their network-wide sums."""
    reactive_power = (
        np.abs(env.device_q_over_p_bounds.astype(np.float64))
        * env.net_load_power_bounds
    )
    rounded = reactive_power.astype(np.float32)
    device_q_maximum = np.where(
        rounded.astype(np.float64) < reactive_power,
        np.nextafter(rounded, np.float32(np.inf)),
        rounded,
    )
    agent_q_maximum = _owner_reduction_bounds(
        device_q_maximum,
        owner_order,
        owner_counts,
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
