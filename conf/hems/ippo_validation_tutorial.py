"""Small HEMS config for the validation-selected sweep tutorial."""

from sageflex.algorithms.ippo import IPPO_DEFINITION
import os

from sageflex.envs import HEMS


TUTORIAL_MODE = os.environ.get("SAGEFLEX_TUTORIAL_MODE", "full")
TRACKING_MODE = os.environ.get("SAGEFLEX_TUTORIAL_TRACKING", "disabled")

if TUTORIAL_MODE == "full":
    hours = 24
    dt = 0.25
    num_parallel_envs = 4
    total_updates = 8
    updates_per_chunk = 4
    ppo_epochs = 4
elif TUTORIAL_MODE == "ci":
    hours = 2
    dt = 0.25
    num_parallel_envs = 1
    total_updates = 1
    updates_per_chunk = 1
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
    algorithm=IPPO_DEFINITION,
    environment=HEMS,
    network_name="hems",
    action_type="discrete",
    discrete_action_bins=5,
    seed=3,
    training_episode_order_seed=42,
    evaluation_seed=12345,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=hours,
    dt=dt,
    profile_assignments={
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
    steps_per_environment_per_update=episode_steps,
    training_updates=total_updates,
    ppo_epochs=ppo_epochs,
    num_minibatches=1,
    updates_per_chunk=updates_per_chunk,
    checkpoint_interval_chunks=1,
    validation_interval_chunks=1,
    test_fraction=0.25,
    validation_fraction=0.25,
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.002,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
    activation="tanh",
    hidden_dim=16,
    anneal_learning_rate=False,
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
