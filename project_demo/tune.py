"""Tune the local MADDPG actors and critics on the same charging sessions."""

from sageflex.algorithm_tools.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="train_maddpg.py",
    parameters={
        "actor_learning_rate": Grid((1e-4, 3e-4)),
        "critic_learning_rate": Grid((1e-3, 3e-3)),
    },
    train_seeds=(42,), seed_aggregation="mean",
    candidate_count=4, sampler_seed=42, execution="sequential",
)
