"""Two sites share a contract for electricity imports."""

import jax.numpy as jnp

from sageflex.envs import DistNetEnv
from devices.charger import CHARGER


class ChargingEnv(DistNetEnv):
    device_specs = (*DistNetEnv.device_specs, CHARGER)
    import_limit_kW = 15.0
    reward_per_kWh = 0.02

    def build_state(self, **fields):
        state = super().build_state(**fields)
        # One car per site, in charger profile order. Parked energy stays fixed off site.
        indices = self.controllable_indices
        initial = self.capacity_list[indices] * state.profile_values["charger"]["init_soc"]
        energy = state.stored_energy_kWh.at[indices].set(initial)
        return state.replace(stored_energy_kWh=jnp.where(state.t == 0, energy, state.stored_energy_kWh))

    def build_network(self, **options):
        super().build_network(**options)
        self.global_constraint_names.append("site_import")
        self.global_constraint_raw_names["site_import"] = "site_import_kW"

    def constraints(
        self, previous_state, actions, device_output, agent_metrics, power_flow_output, next_state,
    ):
        grid = super().constraints(
            previous_state, actions, device_output, agent_metrics, power_flow_output, next_state,
        )
        # The contract covers the two meters, not fixed demand elsewhere on the feeder.
        margin = agent_metrics.net_load.sum() - self.import_limit_kW
        excess = jnp.maximum(margin, 0.0)
        scale = self.import_limit_kW * self.episode_length
        departing = next_state.t * self.dt == previous_state.profile_values["charger"]["departure"]
        return grid.replace(
            agent_applicability={**grid.agent_applicability, "departure_soc": departing},
            raw_global_margins={**grid.raw_global_margins, "site_import_kW": margin},
            raw_global_violations={**grid.raw_global_violations, "site_import_kW": excess},
            normalised_global_margins={**grid.normalised_global_margins, "site_import": margin / scale},
            normalised_global_violations={**grid.normalised_global_violations, "site_import": excess / scale},
            global_applicability={**grid.global_applicability, "site_import": jnp.bool_(True)},
        )

    def rewards(
        self, previous_state, actions, device_output, agent_metrics, power_flow_output,
        next_state, costs, constraints,
    ):
        base = super().rewards(
            previous_state, actions, device_output, agent_metrics, power_flow_output,
            next_state, costs, constraints,
        )
        # Credit energy delivered towards the target, not a command or an initial charge.
        ev = self.controllable_indices
        goal = self.capacity_list[ev] * previous_state.profile_values["charger"]["end_soc_requirement"]
        delivered = jnp.minimum(next_state.stored_energy_kWh[ev], goal) - jnp.minimum(
            previous_state.stored_energy_kWh[ev], goal
        )
        return base + self.reward_per_kWh * delivered
