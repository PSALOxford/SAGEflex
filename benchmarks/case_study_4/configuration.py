"""Connected-feeder storage fleets with explicit physical ratings."""

import numpy as np

from sageflex.algorithms.gradma import GRADMA
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.algorithms.ippo import IPPO
from sageflex.envs.distnet_env import EnvironmentParameters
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
    algorithms = {'ippo': IPPO, 'gradma': GRADMA, 'gradmap_k1': GRADMAP, 'gradmap': GRADMAP}
    configuration = dict(
        algorithm=algorithms[method], environment=CS4DistNetEnv, network_name=network,
        agent_configs=storage_fleet(agents,feeders,stress_ratio,
            demand_encoding_scale,solar_encoding_scale),
        environment_options=dict(network_seed=42, environment_parameters=EnvironmentParameters(
            capacity_scale=1., feeder_base_load_scale=.2, v_min=.9, v_max=1.1,
            distribution_power_flow='implicit_zbus', distribution_derivative='implicit',
            distribution_linear_solver=solver, native_adjoint_tolerance=1e-8,
            native_adjoint_regularization=0.)),
        action_type='continuous', hidden_dims=(16,), activation='tanh',
        initial_log_std=-2., entropy_coefficient=.01,
        seed=seed, training_episode_order_seed=4242, evaluation_seed=12345,
        training_updates=updates, learning_rate=learning_rate, max_gradient_norm=.5,
        num_parallel_envs=batch,
        training_device_ids=training_device_ids,
        hours=steps*.25, dt=.25, steps_per_environment_per_update=steps,
        data_path=data_path, profile_assignments={'assignment':{'agents':'shared',
            'devices':{'demand':'sample_with_replacement','solar':'shared','heat_pump':'shared'},
            'network':{'distribution_demand':'shared','transmission_demand':'shared',
                       'profile_clock':'shared'}}, 'assignment_seed':42},
        constraint_penalties={'soc_step':50., 'soc_end':50., 'voltage':50.},
        validation_fraction=0., validation_seeds=(), test_fraction=31/396,
        selection_strategy='final', updates_per_chunk=min(10,updates),
        validation_interval_chunks=10, checkpoint_interval_chunks=10,
        max_resume_checkpoints=1, evaluation_batch_size=1, tracking_mode='disabled',
        runs_directory=str(runs_directory), run_name=f'cs4_{method}_n{agents}_f{feeders}_s{seed}')
    if method == 'ippo':
        configuration.update(ppo_epochs=10, num_minibatches=1)
    else:
        configuration['checkpoint_environment_step'] = True
        if method in ('gradmap', 'gradmap_k1'):
            configuration['proximal_updates'] = 1 if method == 'gradmap_k1' else 80
    return configuration
