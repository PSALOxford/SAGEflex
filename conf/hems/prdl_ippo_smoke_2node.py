"""Minimal primal-dual IPPO smoke config for initialized HEMS data."""

from sageflex.envs import HEMS


config = dict(
    data_path="hems",
    algorithm="prdl-ippo",
    feasibility_tolerance=1e-3,
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    action_nbins=5,
    seed=42,
    selection_strategy="final",
    validation_seeds=(),
    hours=24,
    dt=0.25,
    data_storage="disk",
    profile_data={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "unique",
            "devices": {"demand": "unique", "solar": "unique", "heat_pump": "unique"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
    num_parallel_envs=1,
    num_dual_iterations=1,
    primal_steps_per_dual=1,
    ppo_epochs=1,
    num_minibatches=1,
    test_prop=2 / 8,
    constraint_lrs={
        "soc_step": 1.0,
        "soc_end": 1.0,
        "temp_step": 1.0,
        "temp_end": 1.0,
        "gen_ramp": 1.0,
        "substation": 1.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.002,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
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
    ],
)
