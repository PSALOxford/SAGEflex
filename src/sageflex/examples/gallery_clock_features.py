"""Time indicators for heat pumps in the two heterogeneous grid examples."""

import jax.numpy as jnp

from sageflex.envs import DistNetEnv, TransDistNetEnv


def heat_pump_observation(env, state, observation):
    base = observation.reshape(-1, 8)
    # Every site has a battery followed by a heat pump or a generator.
    # Passive demand, time and tariffs are duplicated for both devices.
    # Keep all originals on the battery row, adding time indicators in
    # the second row only for buildings with a heat pump.
    t = jnp.minimum(state.t, env.episode_length - 1) * env.dt
    is_heat = jnp.asarray(
        [
            k == "heat_pump"
            for k in env.device_types_list
            if k in ("battery", "heat_pump", "gen")
        ]
    )
    windows = (
        (t >= 14) & (t < 15),
        (t >= 15) & (t < 16),
        (t >= 16) & (t < 19),
        (t >= 23),
    )
    for i, flag in zip((0, 2, 3, 4), windows, strict=True):
        base = base.at[:, i].set(
            jnp.where(is_heat, flag.astype(base.dtype), base[:, i])
        )
    return base.reshape(-1)


class ClockDistribution(DistNetEnv):
    def get_obs(self, state, voltage_observation):
        return heat_pump_observation(
            self, state, super().get_obs(state, voltage_observation)
        )


class ClockCoupled(TransDistNetEnv):
    def get_obs(self, state, voltage_observation):
        return heat_pump_observation(
            self, state, super().get_obs(state, voltage_observation)
        )
