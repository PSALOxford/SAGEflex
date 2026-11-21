"""Real IEEE8500 diagnostic with the published single-device CS4 formulation.

Use the complete corrected CSV package, including training-only normalization.
The shorter update budget measures execution and is not a new learning result.
"""

from benchmarks.case_study_4.single_device import single_device_config


config = single_device_config(
    agents_per_feeder=8500, feeders=1, batch=2, seed=42,
    solver="spineax_cudss", dual_updates=5,
    runs_directory="benchmarks/multi_gpu/results/cs4-runs",
)
config.update(
    training_device_ids=(0, 1), episode_batch_size=2,
    policy_updates_per_dual_update=1,
    updates_per_chunk=1, checkpoint_interval_chunks=1,
    run_name="arc_single_ieee8500_n8500_b2",
)
