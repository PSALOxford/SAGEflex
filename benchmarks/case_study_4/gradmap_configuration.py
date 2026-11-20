"""Public primal-dual GradMAP settings inherited from the archived 100k case."""

import numpy as np

from sageflex.algorithms.gradmap import PRDL_GRADMAP
from sageflex.envs.distnet_env import EnvironmentParameters

from benchmarks.case_study_4.environment import CS4DistNetEnv


CURVE_GRIDS = {
    'eta_1_chg': np.linspace(88, 92, 10), 'eta_0_chg': np.linspace(0, 60, 10),
    'k_chg': np.linspace(3, 10, 10), 'eta_1_dis': np.linspace(88, 92, 10),
    'eta_0_dis': np.linspace(20, 60, 10), 'k_dis': np.linspace(2.5, 10, 10),
}


def sample_controls(agents, ratings, curves):
    """Yield physical controls and passive solar ratios in the original RNG order."""
    counts = [agents // 3 + (index < agents % 3) for index in range(3)]
    for device_type, count in zip(('battery', 'heat_pump', 'gen'), counts, strict=True):
        for within_type in range(count):
            if device_type == 'battery':
                capacity = 10. * ratings.uniform(.7, 1.3)
                power = .5 * capacity
                control = dict(type=device_type, device_name=device_type,
                    capacity=capacity, max_power=power, end_soc_target=.5*capacity,
                    use_nonlinear_efficiency=True, device_safe_clipping=True,
                    deg_cost_coeff=.005,
                    **{name: float(curves.choice(grid)) for name, grid in CURVE_GRIDS.items()})
            elif device_type == 'heat_pump':
                power = 5.6 * ratings.uniform(.7, 1.3)
                control = dict(type=device_type, device_name=device_type,
                    p_rated=power, p_rated_ref=5.6, c_th=2., r_th=5., cop=2.25,
                    theta_r=20., end_temp_target=20., deadband=1.,
                    deg_cost_coeff=.005, device_safe_clipping=True)
            else:
                power = 5. * ratings.uniform(.7, 1.3)
                control = dict(type=device_type, device_name=device_type,
                    p_max=power, p_min=.2*power, ramp_up=.5, ramp_down=.5,
                    cost_coeff_linear=.0916, cost_coeff_quad=.01,
                    device_safe_clipping=True)
            yield control, power, .5 if within_type % 2 == 0 else 1.5


def historical_mixed_fleet(agents, capacity_scale, demand_encoding_scale, solar_encoding_scale):
    """Expand the original type-contiguous fleet and its two independent RNGs."""
    fleet = []
    for control, power, solar_scale in sample_controls(
        agents, np.random.default_rng(42), np.random.default_rng(42),
    ):
        # Match the physical float32 rating after the public capacity scale.
        scaled_power = float(np.float32(np.float32(power)*np.float32(capacity_scale)))
        fleet.append(dict(agent_name=f'agent_{len(fleet)}', devices=[control,
            dict(type='demand', device_name='demand',
                 peak_power_kW=demand_encoding_scale*scaled_power),
            dict(type='solar', device_name='solar',
                 peak_power_kW=solar_encoding_scale*scaled_power*solar_scale)]))
    return fleet


def gradmap_config(*, data_path, runs_directory, agents=1_000_000, feeders=120,
                   batch=96, seed=42, training_device_ids=None,
                   solver='spineax_cudss', demand_encoding_scale=32.,
                   solar_encoding_scale=2., network_name=None, agent_configs=None):
    """Keep 200 fresh gradients, 16,000 Adam steps and 20 dual updates explicit."""
    if network_name is None:
        network_name = 'ieee8500' if feeders == 1 else f'ieee8500_multi_{feeders}'
    if agent_configs is None:
        agent_configs = historical_mixed_fleet(
            agents, .012, demand_encoding_scale, solar_encoding_scale)
    return dict(
        algorithm=PRDL_GRADMAP, environment=CS4DistNetEnv,
        network_name=network_name,
        agent_configs=agent_configs,
        environment_options=dict(network_seed=42,
            environment_parameters=EnvironmentParameters(capacity_scale=.012,
                feeder_base_load_scale=.2, v_min=.9, v_max=1.1,
                distribution_power_flow='implicit_zbus',
                distribution_derivative='implicit', distribution_linear_solver=solver,
                native_adjoint_tolerance=1e-8, native_adjoint_regularization=0.)),
        action_type='continuous', hidden_dims=(16,), activation='tanh',
        initial_log_std=-2., entropy_coefficient=.01, learning_rate=5e-4,
        max_gradient_norm=.5, proximal_updates=80,
        initial_proximal_coefficient=50., minimum_proximal_coefficient=50.,
        maximum_proximal_coefficient=1e4, proximal_adjustment_factor=1.1,
        trust_region_radius=.03, checkpoint_environment_step=True,
        dual_updates=20, policy_updates_per_dual_update=10,
        dual_learning_rates={name: 150. for name in
            ('voltage', 'soc_step', 'soc_end', 'temp_step', 'temp_end', 'gen_ramp')},
        seed=seed, training_episode_order_seed=4242, evaluation_seed=12387,
        num_parallel_envs=batch, training_device_ids=training_device_ids,
        hours=24., dt=.25, steps_per_environment_per_update=96,
        data_path=data_path,
        profile_assignments={'assignment': {'agents': 'shared',
            'devices': {'demand': 'sample_with_replacement', 'solar': 'shared',
                        'heat_pump': 'shared'},
            'network': {'distribution_demand': 'shared', 'profile_clock': 'shared'}},
            'assignment_seed': 42},
        validation_fraction=0., validation_seeds=(), test_fraction=31/396,
        selection_strategy='final', updates_per_chunk=1,
        checkpoint_interval_chunks=100, max_resume_checkpoints=1,
        record_episode_batches=True,
        evaluation_batch_size=1, tracking_mode='disabled',
        runs_directory=str(runs_directory),
        run_name=f'cs4_prdl_gradmap_n{agents}_f{feeders}_b{batch}_s{seed}')
