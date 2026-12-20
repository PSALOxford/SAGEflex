"""Build-time profile requirements owned by built-in network physics."""

from __future__ import annotations

from dataclasses import replace
from importlib.resources import files
from typing import Any

import numpy as np

from sageflex.data.profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ProfileTarget,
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
    if network_name == "ieee8500" or network_name.startswith("ieee8500_multi_"):
        from sageflex.networks.ieee8500 import feeder_node_maps

        with np.load(str(files("sageflex.networks").joinpath("cases/ieee8500/network.npz"))) as archive:
            num_feeders = 1 if network_name == 'ieee8500' else int(network_name.removeprefix('ieee8500_multi_'))
            node_maps = feeder_node_maps(archive['node_names'], num_feeders)
            return tuple(int(index) for mapped in node_maps
                         for index in mapped[archive["placement"] + 3] - 3)
    import pandas as pd
    from sageflex.networks.Network_3ph_pf import Network_3ph, bus_loads_va

    root = files("sageflex.networks").joinpath("cases")
    if network_name == "ieee13":
        buses = Network_3ph.ieee13_buses()
    elif network_name == "ieee123":
        buses = Network_3ph.ieee123_buses(root.joinpath("feeder123"))
    elif network_name == "eulv_reduced":
        buses = pd.read_csv(str(root.joinpath("eulv_reduced", "eulv_bus_df.csv")))
    else:
        name = network_name.removesuffix("_dss")
        buses = pd.read_csv(str(root.joinpath(f"{name}_dss", f"{name}_bus_df.csv")), index_col=0)
    total, wye, delta = bus_loads_va(buses)
    magnitude = np.abs(total) + np.abs(wye) + np.abs(delta)
    return tuple(int(index) for index in np.flatnonzero(magnitude > 1.0e-6))


def transmission_fixed_demand_indices(
    case_name: str,
    connection_bus: int | tuple[int, ...],
) -> tuple[int, ...]:
    """Return fixed-load bus rows, excluding the feeder connection bus."""
    from sageflex.networks.transmission_nr_sparse import (
        _resolve_case_bus_index,
        make_pv_connection_case,
    )

    case = make_pv_connection_case(case_name, connection_bus)
    buses = (connection_bus,) if isinstance(connection_bus, int) else connection_bus
    connection_indices = {
        _resolve_case_bus_index(case, bus, case_name) for bus in buses
    }
    load = np.abs(case.bus[:, 2]) + np.abs(case.bus[:, 3])
    return tuple(
        int(index)
        for index in np.flatnonzero(load > 0.0)
        if int(index) not in connection_indices
    )


def _network_requirement(
    schema: ProfileSchema,
    indices: tuple[int, ...],
    prefix: str,
) -> ProfileRequirement:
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


def build_network_profile_requirements(
    config: Any,
    environment_class: type[Any],
) -> tuple[ProfileRequirement, ...]:
    """Resolve network-owned inputs from the selected environment class."""
    explicit_network = config.environment_options.get("network")
    if explicit_network is not None:
        return explicit_network.profile_requirements
    return environment_class.network_profile_requirements(config)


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


def combine_distribution_requirements(
    requirements: tuple[ProfileRequirement, ...], names: tuple[str, ...]
) -> ProfileRequirement:
    """Reuse one profile library with feeder-qualified, fixed target identities."""
    targets = []
    for name, requirement in zip(names, requirements, strict=True):
        for target in requirement.targets:
            targets.append(
                replace(
                    target,
                    target_index=len(targets),
                    owner_index=len(targets),
                    network_target_name=f"{name}/{target.network_target_name}",
                )
            )
    return ProfileRequirement(
        schema=DISTRIBUTION_DEMAND_SCHEMA, target_kind="network", targets=tuple(targets)
    )


def transmission_profile_requirement(
    case_name: str,
    connection_bus: int | tuple[int, ...],
) -> ProfileRequirement | None:
    """Require profiles only for transmission loads not replaced by feeders."""
    return transmission_profile_requirement_from_indices(
        transmission_fixed_demand_indices(case_name, connection_bus),
    )


def transmission_profile_requirement_from_indices(
    indices: tuple[int, ...],
) -> ProfileRequirement | None:
    """Build the transmission requirement from its already loaded case."""
    if not indices:
        return None
    return _network_requirement(
        TRANSMISSION_DEMAND_SCHEMA,
        indices,
        "bus_row",
    )
