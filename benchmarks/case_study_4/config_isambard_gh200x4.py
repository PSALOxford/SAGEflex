"""Train the published ARC case with four GH200 GPUs and B16/E16."""

from benchmarks.case_study_4.config import experiment


config = experiment(
    feeders=120,
    agents_per_feeder=8500,
    fleet_seed=42,
    batch=16,
    episode_batch_size=16,
    training_device_ids=(0, 1, 2, 3),
    solver="native_lu",
    seed=42,
    dual_updates=10,
    policy_updates_per_dual_update=40,
    control_multiplier=1.8,
    process_dual_lr=600.0,
    feeder_base_load_scale=0.4,
    runs_directory="benchmarks/case_study_4/results/isambard-gh200x4/runs",
)
config["checkpoint_environment_step"] = True
config["run_name"] = "cs4_independent_f120_gh200x4_native_b16_e16"
