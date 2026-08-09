"""Three-seed, single-candidate coupled-network practical-pilot sweep."""

from sageflex.experiments.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../../../baselines/trans_distnet/prdl_mappo_pilot.py",
    parameters={"algorithm.learning_rate": Grid((1e-3,))},
    train_seeds=(3, 7, 11),
    constraint_regime="hard",
    feasibility_tolerance=1e-3,
    seed_aggregation="mean",
    min_successful_seeds=3,
    candidate_count=1,
    sampler_seed=20260801,
    execution="sequential",
    final_fit_data="train_only",
)
