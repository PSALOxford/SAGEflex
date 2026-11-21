"""Expose the current shared weather to all agents without widening observations."""

from benchmarks.case_study_4.single_device import SingleDeviceDistNetEnv


class SharedWeatherSingleDeviceDistNetEnv(SingleDeviceDistNetEnv):
    """Reuse the current heat-pump weather feature for every agent."""

    def get_obs(self, state, voltage_observation):
        observations = super().get_obs(state, voltage_observation).reshape(self.num_agents, 8)
        heat_pump = self.device_plans_by_type["heat_pump"][0].control_positions[0]
        return observations.at[:, 5].set(observations[heat_pump, 5]).reshape(-1)
