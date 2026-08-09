"""Three-seed, single-candidate HEMS practical-pilot sweep."""

from sageflex.experiments.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../../../baselines/hems/ippo_pilot.py",
    parameters={"algorithm.learning_rate": Grid((3e-4,))},
    train_seeds=(3, 7, 11),
    constraint_regime="soft",
    feasibility_tolerance=None,
    seed_aggregation="mean",
    min_successful_seeds=3,
    candidate_count=1,
    sampler_seed=20260801,
    execution="sequential",
    final_fit_data="train_only",
)
