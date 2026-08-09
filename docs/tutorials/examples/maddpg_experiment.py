"""Formal 500-update HEMS experiment for the MADDPG tutorial."""

from maddpg import MADDPG_ENTRY


algorithm_entry = MADDPG_ENTRY

config = dict(
    # Prepare this package with init-data and verify-data before training.
    data_path="tutorial_maddpg_24h",
    algorithm="tutorial_maddpg",
    env_name="hems",
    network_name="hems",
    # MADDPG requires continuous actions. The maintained IPPO config currently
    # uses five-bin discrete actions, so their scores are not a controlled
    # algorithm comparison even though the remaining protocol is aligned.
    action_type="continuous",
    seed=42,
    split_seed=42,
    evaluation_seed=12345,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    # Match conf/hems/ippo.py: 24 hours at 15-minute resolution.
    hours=24,
    dt=0.25,
    # Match its environment interaction budget: 500 x 96 transitions per
    # runner update, repeated for 500 updates.
    episodes_per_batch=500,
    num_updates=500,
    num_envstep_per_update=96,
    # Off-policy optimisation intensity is separate from environment samples.
    gradient_steps_per_update=80,
    hidden_dim=64,
    actor_learning_rate=1e-4,
    critic_learning_rate=1e-3,
    replay_capacity=1_048_576,
    replay_batch_size=1024,
    exploration_std=0.10,
    target_tau=0.005,
    gamma=0.9999,
    max_grad_norm=0.5,
    # Match the maintained IPPO chronological validation/test proportions.
    validation_prop=2 / 8,
    test_prop=2 / 8,
    chunk_updates=10,
    checkpoint_every_chunks=1,
    validation_every_chunks=5,
    data_storage="memory",
    tracking_mode="disabled",
    run_root="runs",
    constraint_coeffs={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
    profile_data={
        "assignment": {
            "agents": "shared",
            "devices": {
                "demand": "shared",
                "solar": "shared",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 42,
    },
    # The fleet is intentionally identical to conf/hems/ippo.py.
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
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=3.8,
                    p_rated_ref=3.8,
                    c_th=2.0,
                    r_th=5.0,
                    cop=2.25,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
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
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=4.0,
                    p_rated_ref=4.0,
                    c_th=2.1,
                    r_th=5.2,
                    cop=2.2,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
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
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=3.6,
                    p_rated_ref=3.6,
                    c_th=1.9,
                    r_th=4.8,
                    cop=2.3,
                    theta_r=19.5,
                    end_temp_target=19.5,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
    ],
)
