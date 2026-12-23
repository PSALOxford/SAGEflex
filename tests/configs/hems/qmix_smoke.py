"""One-update QMIX/HEMS smoke experiment."""

from tests.configs.hems.qmix import config as full_config


config = {
    **full_config,
    "data_path": "hems",
    "profile_assignments": {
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
    "selection_strategy": "final",
    "validation_seeds": (),
    "validation_fraction": 0.0,
    "hours": 1,
    "dt": 0.25,
    "num_parallel_envs": 1,
    "steps_per_environment_per_update": 4,
    "training_updates": 1,
    "replay_capacity": 4,
    "replay_batch_size": 4,
    "learning_starts": 4,
    "gradient_steps_per_update": 1,
    "n_step": 1,
    "target_update_interval": 1,
    "epsilon_anneal_updates": 1,
    "test_fraction": 2 / 8,
    "run_name": "qmix_hems_smoke",
}
