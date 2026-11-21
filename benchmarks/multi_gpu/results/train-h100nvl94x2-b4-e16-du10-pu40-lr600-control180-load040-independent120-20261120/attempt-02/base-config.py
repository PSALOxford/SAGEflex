from benchmarks.case_study_4.independent_feeders import independent_device_config
config=independent_device_config(feeders=1,batch=4,fleet_seed=42)
from dataclasses import replace
environment_parameters=config['environment_options']['environment_parameters']
config['environment_options']['environment_parameters']=replace(
    environment_parameters,
    capacity_scale=environment_parameters.capacity_scale*1.8,
    feeder_base_load_scale=0.4)
from shared_weather import SharedWeatherSingleDeviceDistNetEnv
config['environment']=SharedWeatherSingleDeviceDistNetEnv
