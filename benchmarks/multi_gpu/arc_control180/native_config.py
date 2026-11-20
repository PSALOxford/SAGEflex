"""The ARC capacity-1.8 experiment using the standard SAGEflex runner.

This is a new run entry, not the source snapshot that produced job 9418026.
"""

from dataclasses import replace

from benchmarks.case_study_4.single_device import single_device_config
from benchmarks.case_study_4.repeated_profiles import build_repeated_provider
from benchmarks.multi_gpu.arc_control180.shared_weather import SharedWeatherSingleDeviceDistNetEnv

config = single_device_config(feeders=120, batch=4, dual_updates=10)
config.update(
    environment=SharedWeatherSingleDeviceDistNetEnv,
    episode_provider_factory=build_repeated_provider,
    training_device_ids=(0, 1),
    episode_batch_size=16,
    policy_updates_per_dual_update=40,
    updates_per_chunk=1,
    checkpoint_interval_chunks=10,
    max_resume_checkpoints=2,
    record_episode_batches=True,
)
config['dual_learning_rates'].update(
    {name: 600.0 for name in ('soc_step', 'temp_step', 'gen_ramp', 'voltage')}
)
parameters = config['environment_options']['environment_parameters']
config['environment_options']['environment_parameters'] = replace(
    parameters, capacity_scale=parameters.capacity_scale * 1.8,
    feeder_base_load_scale=0.4,
)
