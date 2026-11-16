"""Explicit fixed-penalty configurations for the paper's learning comparisons."""

from copy import deepcopy

from sageflex.agents.example_fleets import heterogeneous_grid_agent_configs
from sageflex.algorithms.gradma import GRADMA
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.envs.trans_distnet_env import EnvironmentParameters as CoupledParameters


def mixed_fleet(agents):
    """Repeat the declared heterogeneous homes with independent learner names."""
    templates = heterogeneous_grid_agent_configs()
    fleet = []
    for index in range(agents):
        home = deepcopy(templates[index % len(templates)])
        home['agent_name'] = f'agent_{index}'
        fleet.append(home)
    return fleet


def learning_config(*, environment, method, agents, batch, updates, seed,
                    learning_rate, runs_directory, network='ieee123',
                    solver='spineax_cudss', steps=96, data_path='policy_gallery',
                    capacity_scale=1., fleet=None, training_device_ids=None,
                    validation_fraction=31/365, test_fraction=31/365,
                    validation_seeds=(101,), checkpoint_environment_step=True,
                    distribution_power_flow='implicit_zbus',
                    distribution_derivative='implicit'):
    """Return a normal public config; methods share physics and observations."""
    algorithms = {'ippo':IPPO, 'gradma':GRADMA, 'gradmap_k1':GRADMAP, 'gradmap':GRADMAP}
    environments = {'hems':HEMS, 'distnet':DistNetEnv, 'coupled':TransDistNetEnv}
    penalties = {'soc_step':50., 'soc_end':50., 'temp_step':50., 'temp_end':50., 'gen_ramp':50.}
    if environment == 'hems':
        penalties['substation'] = 50.
        options = {'environment_parameters':HEMSParameters(capacity_scale=capacity_scale,
                    substation_import_limit=4.*agents, substation_export_limit=4.*agents)}
        network = 'hems'
    else:
        network_options = dict(capacity_scale=capacity_scale, feeder_base_load_scale=.2,
            v_min=.9, v_max=1.1, distribution_power_flow=distribution_power_flow,
            distribution_derivative=distribution_derivative,
            distribution_linear_solver=solver,
            native_adjoint_tolerance=1e-8, native_adjoint_regularization=0.)
        if environment == 'distnet':
            penalties['voltage'] = 50.
            options = {'environment_parameters':DistributionParameters(**network_options)}
        else:
            penalties.update(distribution_voltage=50., transmission_voltage=50., transmission_lineflow=50.)
            options = {'environment_parameters':CoupledParameters(**network_options,
                transmission_linear_solver=solver, transmission_v_min=1.0178,
                transmission_v_max=1.07, transmission_line_mva_limit=158.),
                'transmission_case':'case14', 'transmission_max_iterations':100,
                'transmission_tolerance':1e-8, 'transmission_power_scale':15.}
        options['network_seed'] = 42
    configuration = dict(algorithm=algorithms[method], environment=environments[environment],
        network_name=network, agent_configs=mixed_fleet(agents) if fleet is None else fleet,
        environment_options=options, action_type='continuous', hidden_dims=(16,),
        activation='tanh', initial_log_std=-2., entropy_coefficient=.01,
        seed=seed, training_episode_order_seed=4242, evaluation_seed=12345,
        training_updates=updates, learning_rate=learning_rate, max_gradient_norm=.5,
        num_parallel_envs=batch, training_device_ids=training_device_ids,
        hours=steps*.25, dt=.25, steps_per_environment_per_update=steps,
        data_path=data_path, profile_assignments={'assignment':{'agents':'shared',
            'devices':{'demand':'sample_with_replacement','solar':'shared','heat_pump':'shared'},
            'network':{'distribution_demand':'shared','transmission_demand':'shared'}},
            'assignment_seed':31415},
        constraint_penalties=penalties, validation_fraction=validation_fraction,
        test_fraction=test_fraction, validation_seeds=validation_seeds,
        selection_strategy='validation' if validation_fraction else 'final',
        updates_per_chunk=min(10,updates), validation_interval_chunks=10,
        checkpoint_interval_chunks=10, max_resume_checkpoints=1,
        evaluation_batch_size=1, tracking_mode='disabled',
        runs_directory=str(runs_directory), run_name=f'{environment}_{method}_n{agents}_s{seed}')
    if method == 'ippo':
        configuration.update(ppo_epochs=10, num_minibatches=1)
    else:
        configuration['checkpoint_environment_step'] = checkpoint_environment_step
        if method in ('gradmap','gradmap_k1'):
            configuration['proximal_updates'] = 1 if method == 'gradmap_k1' else 80
    return configuration
