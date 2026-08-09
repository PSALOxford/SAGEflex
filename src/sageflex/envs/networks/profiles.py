"""Build-time profile requirements owned by built-in network physics."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...data.profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ProfileTarget,
    validate_profile_requirements,
)
DISTRIBUTION_DEMAND_GROUP = "distribution_demand"
TRANSMISSION_DEMAND_GROUP = "transmission_demand"

DISTRIBUTION_DEMAND_SCHEMA = ProfileSchema(
    group=DISTRIBUTION_DEMAND_GROUP,
    signals=(ProfileSignal("demand", "unitless", minimum=0.0, maximum=1.0),),
)
TRANSMISSION_DEMAND_SCHEMA = ProfileSchema(
    group=TRANSMISSION_DEMAND_GROUP,
    signals=(ProfileSignal("demand", "unitless", minimum=0.0, maximum=1.0),),
)


def distribution_fixed_demand_indices(network_name: str) -> tuple[int, ...]:
    """Return feeder phase rows whose built-in base demand is non-zero."""
    from ...networks.Network_3ph_pf_jax import Network_3ph_jax

    model = Network_3ph_jax(network_name=network_name)
    total, wye, delta = model.get_zbus_pf_inps_from_bus_df()
    magnitude = np.abs(total) + np.abs(wye) + np.abs(delta)
    return tuple(int(index) for index in np.flatnonzero(magnitude > 1.0e-6))


def transmission_fixed_demand_indices(
    case_name: str,
    connection_bus: int,
) -> tuple[int, ...]:
    """Return fixed-load bus rows, excluding the feeder connection bus."""
    from ...networks.transmission_nr_sparse import (
        _resolve_case_bus_idx,
        make_pv_connection_case,
    )

    case = make_pv_connection_case(case_name, connection_bus)
    connection_index = _resolve_case_bus_idx(case, connection_bus, case_name)
    load = np.abs(case.bus[:, 2]) + np.abs(case.bus[:, 3])
    return tuple(
        int(index)
        for index in np.flatnonzero(load > 0.0)
        if int(index) != connection_index
    )


def _network_requirement(
    schema: ProfileSchema,
    indices: tuple[int, ...],
    prefix: str,
) -> ProfileRequirement:
    if not indices:
        raise ValueError(
            f"Built-in network profile group {schema.group!r} has no targets."
        )
    return ProfileRequirement(
        schema=schema,
        target_kind="network",
        targets=tuple(
            ProfileTarget(
                target_index=position,
                owner_index=position,
                agent_name=None,
                device_name=None,
                network_target_name=f"{prefix}_{index}",
                scale=1.0,
            )
            for position, index in enumerate(indices)
        ),
    )


def build_network_profile_requirements(config: Any) -> tuple[ProfileRequirement, ...]:
    """Describe fixed-demand inputs for the configured built-in network."""
    explicit_network = config.env_kwargs.get("network")
    if explicit_network is not None:
        requirements = getattr(explicit_network, "profile_requirements", None)
        if not isinstance(requirements, tuple):
            raise TypeError(
                "An explicit NetworkBlock must define profile_requirements "
                "as a tuple."
            )
        if requirements:
            validate_profile_requirements(requirements)
        if any(
            requirement.target_kind != "network"
            for requirement in requirements
        ):
            raise ValueError(
                "NetworkBlock.profile_requirements may contain only network "
                "targets."
            )
        return requirements
    if config.env_name == "hems":
        return ()
    distribution = _network_requirement(
        DISTRIBUTION_DEMAND_SCHEMA,
        distribution_fixed_demand_indices(config.network_name),
        "phase",
    )
    if config.env_name == "distnet":
        return (distribution,)
    if config.env_name != "trans_distnet":
        raise ValueError(f"Unknown built-in environment {config.env_name!r}.")
    case_name = config.env_kwargs.get("transmission_case", "case14")
    connection_bus = config.env_kwargs.get("transmission_connection_bus", 10)
    transmission = _network_requirement(
        TRANSMISSION_DEMAND_SCHEMA,
        transmission_fixed_demand_indices(case_name, connection_bus),
        "bus_row",
    )
    return distribution, transmission


def distribution_profile_requirement(network_name: str) -> ProfileRequirement:
    """Return the requirement installed by one distribution block."""
    return _network_requirement(
        DISTRIBUTION_DEMAND_SCHEMA,
        distribution_fixed_demand_indices(network_name),
        "phase",
    )


def distribution_profile_requirement_from_indices(
    indices: tuple[int, ...],
) -> ProfileRequirement:
    """Build the feeder requirement from indices already loaded by its core."""
    return _network_requirement(DISTRIBUTION_DEMAND_SCHEMA, indices, "phase")


def transmission_profile_requirement(
    case_name: str,
    connection_bus: int,
) -> ProfileRequirement:
    """Return the requirement installed by one transmission block."""
    return _network_requirement(
        TRANSMISSION_DEMAND_SCHEMA,
        transmission_fixed_demand_indices(case_name, connection_bus),
        "bus_row",
    )


def transmission_profile_requirement_from_indices(
    indices: tuple[int, ...],
) -> ProfileRequirement:
    """Build the transmission requirement from its already loaded case."""
    return _network_requirement(
        TRANSMISSION_DEMAND_SCHEMA,
        indices,
        "bus_row",
    )
