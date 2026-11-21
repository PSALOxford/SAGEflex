"""Matched SAGEflex agent fleets for the EPyMARL comparisons."""

from __future__ import annotations

HEMS_BATTERIES = (
    {"capacity": 8.0, "max_power": 3.5, "end_soc_target": 4.0},
    {"capacity": 9.0, "max_power": 4.0, "end_soc_target": 4.5},
    {"capacity": 7.5, "max_power": 3.2, "end_soc_target": 3.75},
)
HEMS_BASE_N_AGENTS = len(HEMS_BATTERIES)
HEMS_SUBSTATION_CAP_KW = 10.0
HEMS_REVERSE_SUBSTATION_CAP_KW = 8.0
COMPARISON_FLEET_CONTRACT = "matched_battery_network_fleets_v3"
COMPARISON_RETURN_CONTRACT = "observed_team_lagrangian_return_v3"
BENCHMARK_CONSTRAINT_PENALTY = 50.0

DISTNET_BATTERIES = (
    {"capacity": 8.0, "max_power": 3.5, "end_soc_target": 4.0},
    {"capacity": 9.0, "max_power": 4.0, "end_soc_target": 4.5},
    {"capacity": 7.5, "max_power": 3.2, "end_soc_target": 3.75},
    {"capacity": 8.5, "max_power": 3.7, "end_soc_target": 4.25},
    {"capacity": 10.0, "max_power": 4.4, "end_soc_target": 5.0},
)
DISTNET_NET_INDICES = (0, 5, 14, 23, 31)

DEMAND_PEAK_POWER_KW = 4.0
SOLAR_PEAK_POWER_KW = 3.0
DISTNET_BASE_N_AGENTS = len(DISTNET_BATTERIES)
DISTNET_CAPACITY_SCALE = 80.0


def build_benchmark_constraint_penalties(
    base_penalties: dict[str, float],
    fleet: str,
) -> dict[str, float]:
    """Apply the matched EPyMARL penalty coefficient to one benchmark fleet."""
    if fleet == "hems":
        matched_names = ("soc_step", "soc_end", "substation")
    elif fleet == "distnet":
        matched_names = ("soc_step", "soc_end", "voltage")
    else:
        raise ValueError("fleet must be exactly 'hems' or 'distnet'.")
    penalties = dict(base_penalties)
    penalties.update(
        {name: BENCHMARK_CONSTRAINT_PENALTY for name in matched_names}
    )
    return penalties


def build_hems_agent_configs(n_agents: int) -> list[dict]:
    """Tile the three canonical HEMS batteries without network scaling."""
    agents = []
    for index in range(n_agents):
        battery = dict(HEMS_BATTERIES[index % len(HEMS_BATTERIES)])
        agents.append(
            {
                "agent_name": f"bat_{index}",
                "devices": [
                    {
                        "type": "battery",
                        "device_name": "battery_main",
                        **battery,
                    },
                    {
                        "type": "demand",
                        "device_name": "demand_main",
                        "peak_power_kW": DEMAND_PEAK_POWER_KW,
                    },
                    {
                        "type": "solar",
                        "device_name": "solar_main",
                        "peak_power_kW": SOLAR_PEAK_POWER_KW,
                    },
                ],
            }
        )
    return agents


def build_hems_environment_options(n_agents: int) -> dict:
    """Match the aggregate network limits used by scalable EPyMARL HEMS."""
    from sageflex.envs.hems import EnvironmentParameters

    network_scale = n_agents / float(HEMS_BASE_N_AGENTS)
    return {
        "environment_parameters": EnvironmentParameters(
            capacity_scale=1.0,
            substation_import_limit=HEMS_SUBSTATION_CAP_KW * network_scale,
            substation_export_limit=(
                HEMS_REVERSE_SUBSTATION_CAP_KW * network_scale
            ),
        )
    }


def build_distnet_agent_configs(n_agents: int) -> list[dict]:
    """Tile the five IEEE13 batteries before the common 80x env scaling."""
    pre_scale = DISTNET_BASE_N_AGENTS / float(n_agents)
    agents = []
    for index in range(n_agents):
        battery = dict(DISTNET_BATTERIES[index % len(DISTNET_BATTERIES)])
        for field in ("capacity", "max_power", "end_soc_target"):
            battery[field] = float(battery[field]) * pre_scale
        net_index = DISTNET_NET_INDICES[index % len(DISTNET_NET_INDICES)]
        battery["net_index"] = net_index
        agents.append(
            {
                "agent_name": f"bat_{index}",
                "devices": [
                    {
                        "type": "battery",
                        "device_name": "battery_main",
                        **battery,
                    },
                    {
                        "type": "demand",
                        "device_name": "demand_main",
                        "peak_power_kW": DEMAND_PEAK_POWER_KW,
                        "net_index": net_index,
                    },
                    {
                        "type": "solar",
                        "device_name": "solar_main",
                        "peak_power_kW": SOLAR_PEAK_POWER_KW,
                        "net_index": net_index,
                    },
                ],
            }
        )
    return agents
