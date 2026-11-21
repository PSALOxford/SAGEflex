from benchmarks.case_study_4.independent_feeders import independent_device_config
config=independent_device_config(feeders=120,batch=4,dual_updates=10,fleet_seed=42)
config['training_device_ids']=(0, 1)
config['episode_batch_size']=16
config['policy_updates_per_dual_update']=40
config['dual_learning_rates'].update({'soc_step': 600.0, 'temp_step': 600.0, 'gen_ramp': 600.0, 'voltage': 600.0})
from dataclasses import replace
environment_parameters=config['environment_options']['environment_parameters']
config['environment_options']['environment_parameters']=replace(
    environment_parameters,
    capacity_scale=environment_parameters.capacity_scale*1.8,
    feeder_base_load_scale=0.4)
from shared_weather import SharedWeatherSingleDeviceDistNetEnv
config['environment']=SharedWeatherSingleDeviceDistNetEnv
