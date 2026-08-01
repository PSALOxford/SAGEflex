"""Three-seed, single-candidate IEEE13 practical-pilot sweep."""

from sageflex.experiments.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../../baselines/distnet_primal_dual_pilot.py",
    parameters={"algorithm.learning_rate": Grid((5e-4,))},
    train_seeds=(3, 7, 11),
    validation_objective="validation/economic_cost_mean",
    seed_aggregation="mean",
    min_successful_seeds=3,
    direction="minimize",
    candidate_count=1,
    sampler_seed=20260801,
    execution="sequential",
    final_fit_data="train_only",
)
