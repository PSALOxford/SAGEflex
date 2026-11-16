"""CS4 source-day solar noise through the public environment authoring hook."""

import jax
import jax.numpy as jnp

from sageflex.data.profile_schema import ProfileRequirement, ProfileSchema, ProfileSignal, ProfileTarget
from sageflex.envs import DistNetEnv
from sageflex.networks import DistributionNetwork


CLOCK = ProfileRequirement(
    schema=ProfileSchema('profile_clock',(
        ProfileSignal('source_global_step','index',minimum=0.,maximum=38015.),)),
    target_kind='network',targets=(ProfileTarget(target_index=0,owner_index=0,
        agent_name=None,device_name=None,network_target_name='clock',scale=1.),))


class CS4DistNetEnv(DistNetEnv):
    """Keep one compact source clock and fixed per-agent solar random streams."""

    @classmethod
    def network_profile_requirements(cls,config):
        return (*super().network_profile_requirements(config),CLOCK)

    def build_network(self,network_name,network_seed,hours,dt,environment_parameters,network):
        # Resolve target ownership once; compiled steps only index this array.
        self.solar_owner_indices = jnp.asarray(
            self.episode_provider.profile_plan.group('solar').owner_indices,dtype=jnp.int32)
        if network is None:
            network = DistributionNetwork.create(network_name=network_name,
                num_meters=self.num_agents,seed=network_seed,
                v_min=environment_parameters.v_min,v_max=environment_parameters.v_max,
                i_limit=environment_parameters.line_amp_limit,
                feeder_base_load_scale=environment_parameters.feeder_base_load_scale,
                meter_to_bus=self.meter_bus_indices,
                distribution_derivative=environment_parameters.distribution_derivative,
                distribution_power_flow=environment_parameters.distribution_power_flow,
                distribution_linear_solver=environment_parameters.distribution_linear_solver,
                native_adjoint_tolerance=environment_parameters.native_adjoint_tolerance,
                native_adjoint_regularization=environment_parameters.native_adjoint_regularization)
            network = network.replace(profile_requirements=(*network.profile_requirements,CLOCK))
        return super().build_network(network_name=network_name,network_seed=network_seed,
            hours=hours,dt=dt,environment_parameters=environment_parameters,network=network)

    def build_state(self,t,stored_energy_kWh,indoor_temperature_degC,
                    previous_generator_power_kW,profile_values,substation_p_kW,
                    v_min_A,v_max_A,v_min_B,v_max_B,v_min_C,v_max_C,
                    max_line_loading,user_state,network_state):
        tick = profile_values['profile_clock']['source_global_step'][0].astype(jnp.int32)
        key = jax.random.fold_in(jax.random.PRNGKey(42+303),tick)
        multipliers = jax.random.uniform(key,(self.num_agents,),dtype=jnp.float64,
            minval=.7,maxval=1.3)
        # Reset and step supply freshly gathered solar power, so apply U once.
        solar = profile_values['solar'].copy({'solar':
            (profile_values['solar']['solar']*multipliers[self.solar_owner_indices]).astype(jnp.float32)})
        profile_values = profile_values.copy({'solar':solar})
        return super().build_state(t,stored_energy_kWh,indoor_temperature_degC,
            previous_generator_power_kW,profile_values,substation_p_kW,
            v_min_A,v_max_A,v_min_B,v_max_B,v_min_C,v_max_C,
            max_line_loading,user_state,network_state)
