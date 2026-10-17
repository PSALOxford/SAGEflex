"""Three-seed, single-candidate IEEE13 practical-pilot sweep."""

from sageflex.algorithm_tools.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../../../baselines/distnet/prdl_mappo_pilot.py",
    parameters={"algorithm.learning_rate": Grid((5e-4,))},
    train_seeds=(3, 7, 11),
    seed_aggregation="mean",
    candidate_count=1,
    sampler_seed=20260801,
    execution="sequential",
    final_fit_data="train_only",
)
