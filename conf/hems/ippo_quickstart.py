"""Small validation-selected IPPO experiment for the landing-page quickstart."""

config = dict(
    data_path="hems",
    algorithm="ippo",
    env_name="hems",
    network_name="hems",
    action_type="continuous",
    seed=7,
    split_seed=7,
    evaluation_seed=101,
    selection_strategy="validation",
    validation_seeds=(11, 23, 47),
    hours=24,
    dt=0.25,
    profile_data={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "unique",
            "devices": {"demand": "unique", "solar": "unique"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    data_storage="memory",
    episodes_per_batch=128,
    num_envstep_per_update=96,
    num_primal_steps=200,
    learning_rate=3e-4,
    ppo_epochs=4,
    num_minibatches=4,
    hidden_dim=64,
    anneal_lr=True,
    chunk_updates=10,
    validation_every_chunks=5,
    validation_prop=2 / 8,
    test_prop=2 / 8,
    constraint_coeffs={
        "soc_step": 1000.0,
        "soc_end": 1000.0,
        "substation": 1000.0,
    },
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=8.0,
                    max_power=3.5,
                    end_soc_target=4.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
    ],
)
