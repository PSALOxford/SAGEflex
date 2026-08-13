"""Small HEMS config for the validation-selected sweep tutorial."""

import os

from sageflex.envs import HEMS


TUTORIAL_MODE = os.environ.get("SAGEFLEX_TUTORIAL_MODE", "full")
TRACKING_MODE = os.environ.get("SAGEFLEX_TUTORIAL_TRACKING", "disabled")

if TUTORIAL_MODE == "full":
    hours = 24
    dt = 0.25
    num_parallel_envs = 4
    num_updates = 8
    chunk_updates = 4
    ppo_epochs = 4
elif TUTORIAL_MODE == "ci":
    hours = 2
    dt = 0.25
    num_parallel_envs = 1
    num_updates = 1
    chunk_updates = 1
    ppo_epochs = 1
else:
    raise ValueError("SAGEFLEX_TUTORIAL_MODE must be exactly 'full' or 'ci'.")

episode_steps = int(round(hours / dt))

if TRACKING_MODE == "disabled":
    tracking_entity = None
elif TRACKING_MODE == "offline":
    tracking_entity = "local-tutorial"
else:
    raise ValueError(
        "SAGEFLEX_TUTORIAL_TRACKING must be exactly 'disabled' or 'offline'."
    )


config = dict(
    data_path="hems",
    algorithm="ippo",
    environment=HEMS,
    network_name="hems",
    action_type="discrete",
    action_nbins=5,
    seed=3,
    split_seed=42,
    evaluation_seed=12345,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=hours,
    dt=dt,
    profile_data={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
    num_parallel_envs=num_parallel_envs,
    num_envstep_per_update=episode_steps,
    num_primal_steps=num_updates,
    ppo_epochs=ppo_epochs,
    num_minibatches=1,
    chunk_updates=chunk_updates,
    checkpoint_every_chunks=1,
    validation_every_chunks=1,
    test_prop=0.25,
    validation_prop=0.25,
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
    tracking_mode=TRACKING_MODE,
    tracking_entity=tracking_entity,
    tracking_project="sageflex-tutorial",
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
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                ),
            ],
        ),
    ],
)
