"""Explicit build-time membership of distribution feeders in a coupled grid."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DistributionFeeder:
    """One independent feeder embedded at a transmission PV bus.

    ``agents`` lists configured agent names, each assigned exactly once across
    feeders. Device ``net_index`` values are local phase rows in this feeder.
    ``power_scale`` multiplies feeder slack kW before conversion to MW; None
    matches the case's replaced load to the feeder's fixed-demand baseline.
    Membership/topology are static; profile trajectories are not copied here.
    """

    name: str
    agents: tuple[str, ...]
    transmission_bus: int
    network_name: str = "ieee13"
    power_scale: float | None = None
