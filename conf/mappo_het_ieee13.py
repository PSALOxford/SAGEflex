"""Config for MAPPO-het on IEEE13 network with 3 heterogeneous agents."""

enable_voltage_penalty = False

config = dict(
    algorithm="mappo_het",
    network_name="ieee13",
    action_type="continuous",
    action_nbins=5,
    seed=42,
    learning_rate=5e-4,
    batch_size=500,
    num_dual_iterations=20,
    primal_steps_per_dual=30,
    ppo_epochs=80,
    num_minibatches=1,
    print_every=5,
    data_size=396,
    test_prop=31 / 396,
    algorithm_dir="rl",
    constraint_lrs={
        "soc_step":  150.0,
        "soc_end":   150.0,
        "temp_step": 150.0,
        "temp_end":  150.0,
        "gen_ramp":  150.0,
        "voltage":   150.0 if enable_voltage_penalty else 0.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.003,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
    agent_configs=[
        dict(
            agent_name="agent_home_0",
            devices=[
                dict(type="battery", device_name="battery_main", capacity=9.0, max_power=4.0,
                     end_soc_target=4.5, solar_scaler=0.8, net_index=0),
                dict(type="heat_pump", device_name="heat_pump_main", p_rated=5.6, p_rated_ref=5.6,
                     c_th=2.0, r_th=5.0, cop=2.25, theta_r=20.0, end_temp_target=20.0,
                     deadband=1.0, temp_t_penalty_coeff=1.0, temp_end_penalty_coeff=2.0),
                dict(type="gen", device_name="gen_main", p_max=4.5, p_min=0.9,
                     ramp_up=0.5, ramp_down=0.5, solar_scaler=1.0, net_index=14),
            ],
        ),
        dict(
            agent_name="agent_home_1",
            devices=[
                dict(type="battery", device_name="battery_main", capacity=10.5, max_power=5.0,
                     end_soc_target=5.25, solar_scaler=1.0),
                dict(type="heat_pump", device_name="heat_pump_living", p_rated=5.2, p_rated_ref=5.6,
                     c_th=2.1, r_th=5.0, cop=2.25, theta_r=20.0, end_temp_target=20.0,
                     deadband=1.0, temp_t_penalty_coeff=1.0, temp_end_penalty_coeff=2.0, net_index=5),
                dict(type="heat_pump", device_name="heat_pump_annex", p_rated=4.8, p_rated_ref=5.6,
                     c_th=1.9, r_th=4.8, cop=2.2, theta_r=19.5, end_temp_target=19.5,
                     deadband=1.0, temp_t_penalty_coeff=1.0, temp_end_penalty_coeff=2.0),
            ],
        ),
        dict(
            agent_name="agent_home_2",
            devices=[
                dict(type="battery", device_name="battery_main", capacity=11.0, max_power=5.5,
                     end_soc_target=5.5, solar_scaler=1.2, net_index=23),
                dict(type="gen", device_name="gen_roof", p_max=4.8, p_min=0.96,
                     ramp_up=0.5, ramp_down=0.5, solar_scaler=0.9, net_index=31),
                dict(type="gen", device_name="gen_garden", p_max=5.3, p_min=1.06,
                     ramp_up=0.5, ramp_down=0.5, solar_scaler=1.15),
            ],
        ),
    ],
)
