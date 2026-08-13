"""Three-home HEMS/IPPO practical-pilot science baseline.

This budget exercises the complete multi-seed science protocol. It is not a
claim of convergence and must not be presented as a canonical HEMS result.
"""

from sageflex.envs import HEMS


SCIENCE_INTENT = {
    "baseline_id": "hems-ippo-pilot-v1",
    "budget_tier": "practical_pilot",
    "claim": "protocol calibration; convergence is not claimed",
    "differentiability": "certified_fixture_only",
}


config = dict(
    data_path="hems",
    algorithm="ippo",
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=3,
    split_seed=20260801,
    evaluation_seed=314159,
    selection_strategy="validation",
    validation_seeds=(271828, 161803, 577215),
    hours=24,
    dt=0.25,
    profile_data={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    data_storage="auto",
    learning_rate=3e-4,
    num_parallel_envs=128,
    num_envstep_per_update=96,
    num_primal_steps=200,
    ppo_epochs=4,
    num_minibatches=4,
    chunk_updates=10,
    checkpoint_every_chunks=1,
    validation_every_chunks=2,
    validation_prop=0.25,
    test_prop=0.25,
    tracking_mode="disabled",
    tracking_entity=None,
    constraint_coeffs={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.002,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
    activation="tanh",
    hidden_dim=64,
    anneal_lr=True,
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
