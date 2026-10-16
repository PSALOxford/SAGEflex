"""Compare learning rates at a fixed budget across three training seeds."""

import os

from sageflex.experiments.sweeps import Grid, SweepSpec


is_ci = os.environ.get("SAGEFLEX_TUTORIAL_MODE", "full") == "ci"
learning_rates = (3e-4, 1e-3) if is_ci else (3e-5, 3e-4, 3e-3)
training_seeds = (3,) if is_ci else (3, 7, 11)

sweep = SweepSpec(
    base_config_path="../../hems/ippo_validation_tutorial.py",
    parameters={
        "algorithm.learning_rate": Grid(learning_rates),
    },
    train_seeds=training_seeds,
    # Train two independent seeds together; the third uses its actual batch size.
    num_parallel_seeds=1 if is_ci else 2,
    seed_aggregation="mean",
    min_successful_seeds=len(training_seeds),
    candidate_count=len(learning_rates),
    sampler_seed=17,
    execution="sequential",
    final_fit_data="train_only",
)
