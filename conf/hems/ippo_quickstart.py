"""Small validation-selected IPPO experiment for the landing-page quickstart."""

from sageflex.envs import HEMS


config = dict(
    data_path="hems",
    algorithm="ippo",
    environment=HEMS,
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
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    data_storage="memory",
    num_parallel_envs=500,
    num_envstep_per_update=96,
    num_primal_steps=300,
    learning_rate=3e-4,
    ppo_epochs=80,
    num_minibatches=1,
    hidden_dim=16,
    anneal_lr=False,
    ent_coef=0.002,
    chunk_updates=10,
    validation_every_chunks=5,
    validation_prop=2 / 8,
    test_prop=2 / 8,
    constraint_coeffs={
        # The soft penalty is large enough for validation to distinguish
        # economically cheap policies that repeatedly request infeasible SOC.
        "soc_step": 200.0,
        "soc_end": 200.0,
        "substation": 200.0,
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
                dict(type="demand", device_name="demand_main", peak_power_kW=1.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="home_1",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=9.0,
                    max_power=4.0,
                    end_soc_target=4.5,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=1.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="home_2",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=7.5,
                    max_power=3.2,
                    end_soc_target=3.75,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=1.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
    ],
)
