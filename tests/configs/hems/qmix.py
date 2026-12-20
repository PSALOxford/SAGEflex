"""Complete 1000-update feed-forward QMIX experiment for discrete HEMS."""

from sageflex.algorithms.qmix import QMIX
from sageflex.envs import HEMS

from tests.configs.hems.ippo import config as hems_reference


config = dict(
    # Experiment and data ---------------------------------------------------
    data_path="hems",
    algorithm=QMIX,
    environment=HEMS,
    network_name="hems",
    action_type="discrete",
    discrete_action_bins=5,
    seed=42,
    training_episode_order_seed=42,
    evaluation_seed=12345,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    validation_fraction=2 / 8,
    test_fraction=2 / 8,
    hours=24,
    dt=0.25,
    profile_assignments={
        # Required: create and verify this package before training.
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
    agent_configs=hems_reference["agent_configs"],
    data_storage="auto",
    tracking_mode="disabled",
    run_name="qmix_hems",
    # Keep validation every 50 updates, but avoid serialising the 154 MiB
    # replay state at the old 10-update logging cadence.
    updates_per_chunk=50,
    validation_interval_chunks=1,
    checkpoint_interval_chunks=2,

    # Decentralized local Q networks and centralized mixer -----------------
    hidden_dims=(64, 64),
    mixer_embedding_dim=32,
    mixer_hypernet_hidden_dim=64,
    agent_parameter_groups={
        "home_0": "shared_home_q",
        "home_1": "shared_home_q",
        "home_2": "shared_home_q",
    },
    # Two 5-bin device controls give each home 5**2 = 25 local joint actions.
    max_joint_actions=256,

    # Rollout, replay, and Bellman updates ---------------------------------
    learning_rate=3e-4,
    max_gradient_norm=0.5,
    # Discount per environment step; n_step below sets the TD return length.
    gamma=0.99,
    num_parallel_envs=128,
    steps_per_environment_per_update=96,
    training_updates=1000,
    replay_capacity=196_608,
    replay_batch_size=4096,
    learning_starts=12_288,
    gradient_steps_per_update=8,
    n_step=8,
    target_update_interval=1,
    target_tau=1.0,

    # Epsilon-greedy exploration ------------------------------------------
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_anneal_updates=300,
    evaluation_epsilon=0.05,

    # Fixed soft-constraint penalties -------------------------------------
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
)
