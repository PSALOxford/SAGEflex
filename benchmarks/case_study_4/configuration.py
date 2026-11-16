"""Connected-feeder storage fleets with explicit physical ratings."""

import numpy as np

from benchmarks.case_study_3.configuration import learning_config
from benchmarks.case_study_4.environment import CS4DistNetEnv


def storage_fleet(agents,feeders,stress_ratio,demand_encoding_scale,solar_encoding_scale):
    """Fix aggregate controlled power per feeder equivalent, independent of N."""
    # Nominal base-feeder active demand in kW, with the declared0.2 background.
    total_power_kW = feeders * (.2 * 10773.17) * stress_ratio
    weights = np.random.default_rng(911).uniform(.8, 1.2, agents)
    powers_kW = total_power_kW * weights / weights.sum()
    return [dict(agent_name=f'agent_{index}', devices=[
        dict(type='battery', device_name='battery', capacity=float(2*power),
             max_power=float(power), end_soc_target=float(power),
             use_nonlinear_efficiency=True, device_safe_clipping=True),
        dict(type='demand',device_name='demand',peak_power_kW=float(demand_encoding_scale*power)),
        dict(type='solar',device_name='solar',peak_power_kW=float(
            solar_encoding_scale*power*(.5 if index%2 == 0 else 1.5))),
    ]) for index, power in enumerate(powers_kW)]


def million_config(*, agents, feeders, stress_ratio, method, batch, updates, seed,
                   learning_rate,runs_directory,data_path,demand_encoding_scale,solar_encoding_scale,
                   training_device_ids=None,
                   solver='spineax_cudss', steps=96):
    network = 'ieee8500' if feeders == 1 else f'ieee8500_multi_{feeders}'
    configuration = learning_config(environment='distnet', method=method,
        agents=agents, batch=batch, updates=updates, seed=seed,
        learning_rate=learning_rate, runs_directory=runs_directory,
        network=network, solver=solver, steps=steps, data_path=data_path,
        capacity_scale=1.,fleet=storage_fleet(agents,feeders,stress_ratio,
            demand_encoding_scale,solar_encoding_scale),
        training_device_ids=training_device_ids,
        validation_fraction=0., validation_seeds=(), test_fraction=31/396)
    configuration['constraint_penalties'] = {'soc_step':50., 'soc_end':50., 'voltage':50.}
    configuration['environment'] = CS4DistNetEnv
    configuration['profile_assignments']['assignment']['network']['profile_clock'] = 'shared'
    configuration['profile_assignments']['assignment_seed'] = 42
    configuration['run_name'] = f'cs4_{method}_n{agents}_f{feeders}_s{seed}'
    return configuration
