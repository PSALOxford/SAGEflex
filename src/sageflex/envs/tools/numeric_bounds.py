"""Build-time bounds for environment observations, costs and constraints."""

from __future__ import annotations

import chex
import jax.numpy as jnp
import numpy as np

from ..networks.api import NetworkNumericBounds
from .numerics import (
    float32_ceiling,
    float32_division_upper_bound,
    float32_reduction_upper_bound,
)


def _normalisation_denominator(
    minimum: chex.Array,
    maximum: chex.Array,
    name: str,
) -> np.ndarray:
    """Build the exact finite float32 denominator used by observations."""
    minimum_f32 = np.asarray(minimum, dtype=np.float32)
    maximum_f32 = np.asarray(maximum, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        value_range = np.subtract(
            maximum_f32,
            minimum_f32,
            dtype=np.float32,
        )
        denominator = np.add(
            value_range,
            np.float32(1.0e-5),
            dtype=np.float32,
        )
    if np.any(~np.isfinite(denominator)) or np.any(
        denominator < np.finfo(np.float32).tiny
    ):
        raise ValueError(
            f"Normalization denominator for {name} must remain a normal "
            "positive float32 value."
        )
    return denominator


def _validate_normalised_interval(
    input_abs_bound: np.ndarray,
    minimum: chex.Array,
    denominator: chex.Array,
    name: str,
) -> None:
    """Require both endpoints of a bounded signal to normalize finitely."""
    bound = np.asarray(input_abs_bound)
    minimum_f32 = np.asarray(minimum)
    denominator_f32 = np.asarray(denominator)
    if (
        bound.dtype != np.float32
        or minimum_f32.dtype != np.float32
        or denominator_f32.dtype != np.float32
        or bound.shape != minimum_f32.shape
        or bound.shape != denominator_f32.shape
        or np.any(~np.isfinite(bound))
        or np.any(bound < 0.0)
    ):
        raise TypeError(f"{name} normalization bounds must be exact float32 vectors.")
    with np.errstate(over="ignore", invalid="ignore"):
        lower_numerator = np.subtract(
            -bound,
            minimum_f32,
            dtype=np.float32,
        )
        upper_numerator = np.subtract(
            bound,
            minimum_f32,
            dtype=np.float32,
        )
    if np.any(~np.isfinite(lower_numerator)) or np.any(~np.isfinite(upper_numerator)):
        raise ValueError(
            f"Reachable {name} observation normalization must remain finite in float32."
        )
    for index, (bound_value, minimum_value, denominator_value) in enumerate(
        zip(bound, minimum_f32, denominator_f32, strict=True)
    ):
        numerator_bound = float32_reduction_upper_bound(
            np.asarray(
                [abs(bound_value), abs(minimum_value)],
                dtype=np.float32,
            ),
            f"Maximum {name} normalization numerator at row {index}",
        )
        try:
            float32_division_upper_bound(
                float(numerator_bound),
                float(denominator_value),
                f"Reachable {name} observation normalization",
            )
        except ValueError as exc:
            raise ValueError(
                f"Reachable {name} observation normalization must remain "
                "finite in float32."
            ) from exc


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


def validate_network_numeric_bounds(env) -> None:
    """Reject configurations outside the network's finite input domain."""
    if not hasattr(env.network, "injection_component_abs_limit"):
        raise TypeError(
            "NetworkBlock must define injection_component_abs_limit as "
            "a positive float32 scalar."
        )
    limit = np.asarray(env.network.injection_component_abs_limit)
    if (
        limit.shape != ()
        or limit.dtype != np.float32
        or not np.isfinite(limit)
        or limit <= 0.0
    ):
        raise TypeError(
            "NetworkBlock.injection_component_abs_limit must be a "
            "positive finite float32 scalar."
        )
    invalid = np.flatnonzero(
        (env.agent_net_load_abs_bounds > limit) | (env.agent_q_abs_bounds > limit)
    )
    if invalid.size:
        names = tuple(env.agents[int(index)] for index in invalid)
        raise ValueError(
            "Maximum meter P/Q injection exceeds the network block's "
            f"finite input limit for agents={names}."
        )
    if env.network_net_load_abs_bound > limit or env.network_q_abs_bound > limit:
        raise ValueError(
            "Maximum aggregate P/Q injection exceeds the network "
            "network's finite input limit."
        )
    if not hasattr(env.network, "numeric_bounds"):
        raise TypeError(
            "NetworkBlock must implement numeric_bounds() for successful "
            "substation P/Q outputs."
        )
    bounds = env.network.numeric_bounds(
        np.float32(env.network_net_load_abs_bound),
        np.float32(env.network_q_abs_bound),
    )
    if not isinstance(bounds, NetworkNumericBounds):
        raise TypeError(
            "NetworkBlock.numeric_bounds() must return NetworkNumericBounds."
        )
    for name, value in (
        ("substation_p_abs_kW", bounds.substation_p_abs_kW),
        ("substation_q_abs_kVAr", bounds.substation_q_abs_kVAr),
        ("voltage_abs_pu", bounds.voltage_abs_pu),
        ("line_current_abs_A", bounds.line_current_abs_A),
        ("line_flow_abs_MVA", bounds.line_flow_abs_MVA),
    ):
        array = np.asarray(value)
        if (
            array.shape != ()
            or array.dtype != np.float32
            or not np.isfinite(array)
            or array < 0.0
        ):
            raise TypeError(
                f"NetworkNumericBounds.{name} must be an exact finite "
                "non-negative np.float32 scalar."
            )
    env.network_numeric_bounds = bounds


def initialize_observation_normalisation(env) -> None:
    """Create finite float32 denominators from the training ranges."""
    denominators: dict[str, np.ndarray] = {}
    for minimum, maximum, name in (
        (env.import_price_min, env.import_price_max, "import_price"),
        (env.export_price_min, env.export_price_max, "export_price"),
        (env.net_demand_min, env.net_demand_max, "net_demand"),
        (env.outdoor_temp_min, env.outdoor_temp_max, "outdoor_temp"),
    ):
        if bool(jnp.any(minimum > maximum)):
            raise ValueError(f"Normalization minima must not exceed maxima for {name}.")
        denominators[name] = _normalisation_denominator(
            minimum,
            maximum,
            name,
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


def validate_runtime_numeric_bounds(env) -> None:
    """Check reachable observations, power, constraints, costs and rewards."""
    passive_maximum = require_vector(
        env.episode_provider.passive_net_max_abs_by_agent,
        "passive_net_max_abs_by_agent",
        env.num_agents,
    )
    tariff_maximum = require_vector(
        env.episode_provider.tariff_max_abs_by_agent,
        "tariff_max_abs_by_agent",
        env.num_agents,
    )
    passive_maximum_np = np.asarray(passive_maximum, dtype=np.float32)
    tariff_maximum_np = np.asarray(tariff_maximum, dtype=np.float32)
    for values, name in (
        (passive_maximum_np, "passive_net_max_abs_by_agent"),
        (tariff_maximum_np, "tariff_max_abs_by_agent"),
    ):
        if np.any(values < 0.0):
            raise ValueError(f"{name} must be non-negative.")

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
    validate_observation_bounds(env, passive_maximum_np, tariff_maximum_np)
    local_cost_maximum = _owner_reduction_bounds(
        env.device_local_cost_bounds,
        owners,
        env.num_agents,
        "Maximum aggregated device-local cost",
    )

    initialize_agent_constraint_bounds(env, owners)

    initialize_network_power_bounds(env, reachable_net_load, owners)

    validate_cost_and_reward_bounds(
        env, reachable_net_load, tariff_maximum_np, local_cost_maximum
    )


def validate_observation_bounds(
    env,
    passive_maximum_np: np.ndarray,
    tariff_maximum_np: np.ndarray,
) -> None:
    """Check observation scaling over the declared profile domain."""
    _validate_normalised_interval(
        passive_maximum_np,
        env.net_demand_min,
        env.net_demand_normalisation,
        "net_demand",
    )
    for minimum, denominator, name in (
        (
            env.import_price_min,
            env.import_price_normalisation,
            "import_price",
        ),
        (
            env.export_price_min,
            env.export_price_normalisation,
            "export_price",
        ),
    ):
        _validate_normalised_interval(
            tariff_maximum_np,
            minimum,
            denominator,
            name,
        )
    num_heat_pumps = env.device_type_counts.get("heat_pump", 0)
    if num_heat_pumps:
        schema = env.device_specs_by_type["heat_pump"].profile_schema
        if schema is None:
            raise ValueError(
                "Standard heat-pump observation requires a profile schema."
            )
        outdoor_signal = next(
            (signal for signal in schema.signals if signal.name == "outdoor_temp"),
            None,
        )
        if (
            outdoor_signal is None
            or outdoor_signal.minimum is None
            or outdoor_signal.maximum is None
        ):
            raise ValueError(
                "Standard heat-pump observation requires finite outdoor_temp "
                "schema bounds."
            )
        outdoor_bound = np.full(
            (num_heat_pumps,),
            max(
                abs(float(outdoor_signal.minimum)),
                abs(float(outdoor_signal.maximum)),
            ),
            dtype=np.float32,
        )
        _validate_normalised_interval(
            outdoor_bound,
            env.outdoor_temp_min,
            env.outdoor_temp_normalisation,
            "outdoor_temp",
        )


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


def validate_cost_and_reward_bounds(
    env,
    reachable_net_load: np.ndarray,
    tariff_maximum_np: np.ndarray,
    local_cost_maximum: np.ndarray,
) -> None:
    """Check cost and reward bounds in runtime arithmetic order."""
    # Mirror `aggregate_agent_metrics` exactly: float32 net load is first
    # multiplied by tariff, then by dt, before local cost is added.
    reachable_net_load_f32 = np.asarray(reachable_net_load, dtype=np.float32)
    tariff_maximum_f32 = tariff_maximum_np
    local_cost_maximum_f32 = np.asarray(local_cost_maximum, dtype=np.float32)
    runtime_dt = np.float32(env.dt)
    try:
        priced_power_bound = np.asarray(
            [
                float32_ceiling(
                    float(power) * float(tariff),
                    f"Maximum priced power for agent {agent_index}",
                )
                for agent_index, (power, tariff) in enumerate(
                    zip(
                        reachable_net_load_f32,
                        tariff_maximum_f32,
                        strict=True,
                    )
                )
            ],
            dtype=np.float32,
        )
        energy_cost_bound = np.asarray(
            [
                float32_ceiling(
                    float(priced_power) * float(runtime_dt),
                    f"Maximum energy cost for agent {agent_index}",
                )
                for agent_index, priced_power in enumerate(priced_power_bound)
            ],
            dtype=np.float32,
        )
        cost_bound = np.asarray(
            [
                float32_reduction_upper_bound(
                    np.asarray([local, energy], dtype=np.float32),
                    f"Maximum total cost for agent {agent_index}",
                )
                for agent_index, (local, energy) in enumerate(
                    zip(
                        local_cost_maximum_f32,
                        energy_cost_bound,
                        strict=True,
                    )
                )
            ],
            dtype=np.float32,
        )
    except ValueError as exc:
        raise ValueError(
            "Maximum device-local plus energy cost must remain finite in float32."
        ) from exc
    mean_power_scale = np.float32(np.asarray(env.mean_power_scale))
    try:
        scaled_cost_bound = np.asarray(
            [
                float32_division_upper_bound(
                    float(cost),
                    float(mean_power_scale),
                    f"Maximum scaled cost for agent {agent_index}",
                )
                for agent_index, cost in enumerate(cost_bound)
            ],
            dtype=np.float32,
        )
        normalised_cost_bound = np.asarray(
            [
                float32_ceiling(
                    float(cost) * 200.0,
                    f"Maximum normalised cost for agent {agent_index}",
                )
                for agent_index, cost in enumerate(scaled_cost_bound)
            ],
            dtype=np.float32,
        )
    except ValueError as exc:
        raise ValueError(
            "Maximum normalised agent cost must remain finite in float32."
        ) from exc
    try:
        base_reward_magnitude = np.asarray(
            [
                float32_division_upper_bound(
                    float(cost),
                    1000.0,
                    f"Maximum reward magnitude for agent {agent_index}",
                )
                for agent_index, cost in enumerate(normalised_cost_bound)
            ],
            dtype=np.float32,
        )
        for agent_index, reward in enumerate(base_reward_magnitude):
            float32_reduction_upper_bound(
                np.asarray(
                    [reward, env.environment_parameters.solver_failure_penalty],
                    dtype=np.float32,
                ),
                f"Maximum failure reward for agent {agent_index}",
            )
    except ValueError as exc:
        raise ValueError(
            "Maximum failure-adjusted reward magnitude must remain finite in float32."
        ) from exc


def require_vector(
    values: chex.Array,
    value_name: str,
    size: int,
) -> jnp.ndarray:
    expected_shape = (size,)
    dtype = getattr(values, "dtype", None)
    shape = getattr(values, "shape", None)
    if dtype != jnp.float32 or shape != expected_shape:
        raise ValueError(
            f"Normalization value {value_name!r} must be float32 with "
            f"shape {expected_shape}; received {dtype} {shape}."
        )
    if not bool(jnp.all(jnp.isfinite(values))):
        raise ValueError(f"Normalization value {value_name!r} must be finite.")
    return jnp.asarray(values)
