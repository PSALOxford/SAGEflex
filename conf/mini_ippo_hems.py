"""Compact IPPO config for the grouped-agent simple HEMS environment."""
from pathlib import Path

from sageflex.data.providers import InMemoryEpisodeProvider

config = dict(
    algorithm="ippo",
    network_name="hems",
    action_type="discrete",  # 'continuous' or 'discrete'
    action_nbins=5,
    seed=42,
    learning_rate=3e-4,
    num_envs=5,
    episodes_per_batch=5,  # is this the same as num_envs?
    num_envstep_per_update=96,
    num_primal_steps=100,
    ppo_epochs=80,
    num_minibatches=1,
    print_every=10,
    data_size=396,
    test_prop=31 / 396,
    algorithm_dir="rl",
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
    hidden_dim=16,
    anneal_lr=False,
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
                    solar_scaler=0.8,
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
                    temp_t_penalty_coeff=1.0,
                    temp_end_penalty_coeff=2.0,
                ),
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
                    solar_scaler=1.0,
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
                    temp_t_penalty_coeff=1.0,
                    temp_end_penalty_coeff=2.0,
                ),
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
                    solar_scaler=1.1,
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
                    temp_t_penalty_coeff=1.0,
                    temp_end_penalty_coeff=2.0,
                ),
            ],
        ),
    ],
)

config["episode_provider"] = InMemoryEpisodeProvider(
    data_path=Path("src/sageflex/data/envs"),
    num_devices=6,
    episode_length=96,
    episodes_per_batch=int(config["episodes_per_batch"]),
    data_size=int(config["data_size"]),
)
