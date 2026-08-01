"""Two-candidate validation-selected HEMS tutorial sweep."""

from sageflex.experiments.sweeps import Grid, SweepSpec


sweep = SweepSpec(
    base_config_path="../ippo_hems_validation_tutorial.py",
    parameters={
        "algorithm.learning_rate": Grid((3e-4, 1e-3)),
    },
    train_seeds=(3,),
    validation_objective="validation/economic_cost_mean",
    seed_aggregation="mean",
    min_successful_seeds=1,
    direction="minimize",
    candidate_count=2,
    sampler_seed=17,
    execution="sequential",
    final_fit_data="train_only",
)
