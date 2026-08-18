"""Small explicit device fleets shared by repository experiment configs."""


def heterogeneous_grid_agent_configs() -> list[dict[str, object]]:
    """Return the three-agent heterogeneous grid benchmark layout."""
    return [
        {
            "agent_name": "agent_home_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 9.0,
                    "max_power": 4.0,
                    "end_soc_target": 4.5,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 5.6,
                    "p_rated_ref": 5.6,
                    "c_th": 2.0,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
        {
            "agent_name": "agent_home_1",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_aux",
                    "capacity": 10.5,
                    "max_power": 5.0,
                    "end_soc_target": 5.25,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_living",
                    "p_rated": 5.2,
                    "p_rated_ref": 5.6,
                    "c_th": 2.1,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
        {
            "agent_name": "agent_home_2",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_peak",
                    "capacity": 11.0,
                    "max_power": 5.5,
                    "end_soc_target": 5.5,
                },
                {
                    "type": "gen",
                    "device_name": "gen_roof",
                    "p_max": 4.8,
                    "p_min": 0.96,
                    "ramp_up": 0.5,
                    "ramp_down": 0.5,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
    ]
