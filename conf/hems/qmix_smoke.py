"""One-update QMIX/HEMS smoke experiment."""

from qmix import config as full_config


config = {
    **full_config,
    "selection_strategy": "final",
    "validation_seeds": (),
    "validation_prop": 0.0,
    "episode_length": 4,
    "env_kwargs": {"hours": 1, "dt": 0.25},
    "episodes_per_batch": 1,
    "num_envstep_per_update": 4,
    "num_primal_steps": 1,
    "replay_capacity": 4,
    "replay_batch_size": 4,
    "learning_starts": 4,
    "gradient_steps_per_update": 1,
    "n_step": 1,
    "target_update_interval": 1,
    "epsilon_anneal_updates": 1,
    "test_prop": 2 / 8,
    "run_name": "qmix_hems_smoke",
}
