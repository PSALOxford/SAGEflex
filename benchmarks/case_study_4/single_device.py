"""One historical controllable device per agent, with passive meter profiles."""

from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.data.profile_schema import ProfileRequirement, ProfileTarget
from sageflex.devices.demand import DEVICE_SPEC as DEMAND_SPEC
from sageflex.devices.solar import DEVICE_SPEC as SOLAR_SPEC
from sageflex.env_tools.numerics import float32_reduction_upper_bound
from sageflex.envs.distnet_env import DistNetEnv, EnvironmentParameters
from sageflex.networks import DistributionNetwork

from benchmarks.case_study_4.environment import CLOCK, CS4DistNetEnv
from benchmarks.case_study_4.gradmap_configuration import gradmap_config, historical_mixed_fleet


def repeated_placements(agents_per_feeder, feeders):
    """Repeat the archived seeded load-conductor placement on each feeder."""
    with np.load(str(files('sageflex.data').joinpath('networks/ieee8500/network.npz'))) as archive:
        placement = archive['placement']
        names = archive['node_names']
    chosen = np.random.RandomState(42).choice(
        placement, agents_per_feeder, replace=agents_per_feeder > len(placement))
    if feeders == 1:
        return chosen
    high_voltage = np.flatnonzero(np.char.startswith(names, 'HVMV_SUB_HSB.'))
    private = np.setdiff1d(np.arange(len(names)), np.r_[0:3, high_voltage])
    local_positions = np.searchsorted(private, chosen + 3)
    return np.concatenate([3 + feeder * len(private) + local_positions
                           for feeder in range(feeders)])


class SingleDeviceDistNetEnv(CS4DistNetEnv):
    """Keep passive demand/PV at the meter rather than creating extra devices."""

    @classmethod
    def network_profile_requirements(cls, config):
        requirements = list(DistNetEnv.network_profile_requirements(config)) + [CLOCK]
        for spec, name, sign in ((DEMAND_SPEC, 'demand', 1.), (SOLAR_SPEC, 'solar', -1.)):
            targets = tuple(ProfileTarget(
                target_index=index, owner_index=index, agent_name=agent['agent_name'],
                device_name=None, network_target_name=f'{name}_{index}',
                scale=agent['devices'][0][f'passive_{name}_peak_kW'])
                for index, agent in enumerate(config.agent_configs))
            requirements.append(ProfileRequirement(
                schema=spec.profile_schema, target_kind='network', targets=targets,
                net_demand_signal=name, net_demand_sign=sign))
        return tuple(requirements)

    def build_network(self, network_name, network_seed, hours, dt, environment_parameters, network):
        self.agents_per_feeder = self.agent_configs[0]['devices'][0]['agents_per_feeder']
        # Bound the extra meter profiles before the public network is installed.
        demand = self.episode_provider.profile_plan.group('demand').scales
        solar = self.episode_provider.profile_plan.group('solar').scales
        passive_bound = demand.astype(np.float64) + 1.3 * solar.astype(np.float64)
        active_bound = np.asarray(self.net_load_power_bounds, dtype=np.float64)
        total_bound = np.nextafter((active_bound + passive_bound).astype(np.float32), np.float32(np.inf))
        reactive_bound = np.nextafter((.2 * total_bound.astype(np.float64)).astype(np.float32), np.float32(np.inf))
        self.agent_net_load_abs_bounds = total_bound
        self.agent_q_abs_bounds = reactive_bound
        self.network_net_load_abs_bound = float32_reduction_upper_bound(total_bound, 'CS4 meter power')
        self.network_q_abs_bound = float32_reduction_upper_bound(reactive_bound, 'CS4 meter reactive power')
        if network is None:
            network = DistributionNetwork.create(
                network_name=network_name, num_meters=self.num_agents, seed=network_seed,
                v_min=environment_parameters.v_min, v_max=environment_parameters.v_max,
                i_limit=environment_parameters.line_amp_limit,
                feeder_base_load_scale=environment_parameters.feeder_base_load_scale,
                meter_to_bus=self.meter_bus_indices,
                distribution_derivative=environment_parameters.distribution_derivative,
                distribution_power_flow=environment_parameters.distribution_power_flow,
                distribution_linear_solver=environment_parameters.distribution_linear_solver,
                native_adjoint_tolerance=environment_parameters.native_adjoint_tolerance,
                native_adjoint_regularization=environment_parameters.native_adjoint_regularization)
            network = network.replace(profile_requirements=tuple(
                group.requirement for group in self.episode_provider.profile_plan.groups
                if group.requirement.target_kind == 'network'))
        DistNetEnv.build_network(self, network_name=network_name, network_seed=network_seed,
            hours=hours, dt=dt, environment_parameters=environment_parameters, network=network)

    def build_state(self, t, stored_energy_kWh, indoor_temperature_degC,
                    previous_generator_power_kW, profile_values, substation_p_kW,
                    v_min_A, v_max_A, v_min_B, v_max_B, v_min_C, v_max_C,
                    max_line_loading, user_state, network_state):
        tick = profile_values['profile_clock']['source_global_step'][0].astype(jnp.int32)
        key = jax.random.fold_in(jax.random.PRNGKey(345), tick)
        # Replicated feeders see the verified single-feeder solar realization.
        multipliers = jax.random.uniform(key, (self.agents_per_feeder,), dtype=jnp.float64,
                                        minval=.7, maxval=1.3)
        multipliers = jnp.tile(multipliers, self.num_agents // self.agents_per_feeder)
        solar = profile_values['solar'].copy({'solar':
            (profile_values['solar']['solar'] * multipliers).astype(jnp.float32)})
        return DistNetEnv.build_state(self, t, stored_energy_kWh, indoor_temperature_degC,
            previous_generator_power_kW, profile_values.copy({'solar': solar}), substation_p_kW,
            v_min_A, v_max_A, v_min_B, v_max_B, v_min_C, v_max_C,
            max_line_loading, user_state, network_state)

    @staticmethod
    def passive_meter_power(state):
        return state.profile_values['demand']['demand'] - state.profile_values['solar']['solar']

    def aggregate_agent_metrics(self, state, buffers):
        metrics = super().aggregate_agent_metrics(state, buffers)
        power = metrics.net_load + self.passive_meter_power(state)
        tariff = state.profile_values['agent']
        energy_cost = (jax.nn.relu(power) * tariff['import_price']
                       - jax.nn.relu(-power) * tariff['export_price']) * self.dt
        local_cost = self.mapping.sum_device_values_to_agents(buffers.local_raw_cost)
        return metrics._replace(net_load=power.astype(jnp.float32),
                               raw_cost=(local_cost + energy_cost).astype(jnp.float32))

    def network_step(self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None):
        # The archived model uses Q/P=.2 for the complete signed meter injection.
        return super().network_step(state, meter_p_kW, .2 * meter_p_kW,
                                    adjoint_diagnostic=adjoint_diagnostic)

    def get_obs(self, state, voltage_observation):
        observations = super().get_obs(state, voltage_observation).reshape(self.num_agents, 8)
        passive = (self.passive_meter_power(state) - self.net_demand_min) / self.net_demand_normalisation
        # Preserve the archived intentional voltage feature scale, independently
        # of the unchanged physical voltage limits at 0.9 and 1.1 pu.
        voltage = (jnp.asarray(voltage_observation, dtype=jnp.float32) - 1.) / .05
        return observations.at[:, 2].set(passive).at[:, 7].set(voltage).reshape(-1)


def single_device_config(*, data_path='cs4_ieee8500_single_device_20261116',
                         runs_directory='runs', agents_per_feeder=8500, feeders=1,
                         batch=5, seed=42, solver='spineax_cudss', dual_updates=20):
    """Match the reference aggregate rating, then repeat the same feeder fleet."""
    scale = .012 * 100000 / agents_per_feeder
    base = historical_mixed_fleet(agents_per_feeder, scale, 32., 2.)
    placements = repeated_placements(agents_per_feeder, feeders)
    fleet = []
    for feeder in range(feeders):
        for local, agent in enumerate(base):
            control, demand, solar = agent['devices']
            index = feeder * agents_per_feeder + local
            control = dict(control, net_index=int(placements[index]),
                passive_demand_peak_kW=demand['peak_power_kW'],
                passive_solar_peak_kW=solar['peak_power_kW'],
                agents_per_feeder=agents_per_feeder)
            fleet.append(dict(agent_name=f'agent_{index}', devices=[control]))
    config = gradmap_config(data_path=data_path, runs_directory=runs_directory,
        agents=agents_per_feeder, feeders=feeders, batch=batch, seed=seed,
        training_device_ids=None, solver=solver)
    config.update(environment=SingleDeviceDistNetEnv, agent_configs=fleet,
        dual_updates=dual_updates,
        environment_options=dict(network_seed=42, environment_parameters=EnvironmentParameters(
            capacity_scale=scale, feeder_base_load_scale=.2, v_min=.9, v_max=1.1,
            distribution_power_flow='implicit_zbus', distribution_derivative='implicit',
            distribution_linear_solver=solver, native_adjoint_tolerance=1e-8,
            native_adjoint_regularization=0.)),
        run_name=f'cs4_single_device_n{len(fleet)}_f{feeders}_b{batch}_s{seed}')
    config['profile_assignments']['assignment']['network'].update(
        demand='sample_with_replacement', solar='shared')
    return config
