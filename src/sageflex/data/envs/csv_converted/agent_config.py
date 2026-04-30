config = {
    "agent_configs": [
        {
            "agent_name": "site_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 10.0,
                    "max_power": 5.0,
                    "solar_scaler": 1.0,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 4.0,
                    "solar_scaler": 1.0,
                },
            ],
        }
    ],
    "block_contract_variant": "hems-block-signals-v1",
}
