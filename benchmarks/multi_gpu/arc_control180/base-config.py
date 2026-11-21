from benchmarks.case_study_4.single_device import single_device_config
config=single_device_config(feeders=1,batch=4)
from dataclasses import replace
environment_parameters=config['environment_options']['environment_parameters']
config['environment_options']['environment_parameters']=replace(
    environment_parameters,
    capacity_scale=environment_parameters.capacity_scale*1.8,
    feeder_base_load_scale=0.4)
from benchmarks.multi_gpu.arc_control180.shared_weather import SharedWeatherSingleDeviceDistNetEnv
config['environment']=SharedWeatherSingleDeviceDistNetEnv
