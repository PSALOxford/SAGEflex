"""Readable custom HEMS for the custom environment guide."""

from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Self

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs import ArraySpec, DeviceNumericBounds, DeviceSpec, HEMS
from sageflex.devices import DEVICE_SPECS
from sageflex.env_tools.spaces import Box


RESEARCH_SUBSTATION_CAP_KW = 5.0
ACTION_PENALTY = 0.02


@dataclass(frozen=True, slots=True)
class BlockFixedLoad:
    """One constant import-positive load with no action or time-series input."""

    power_kW: np.float32

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scale: float,
        default_action_type: str,
    ) -> Self:
        del dt, episode_length, capacity_scale, default_action_type
        value = config.get("power_kW")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("fixed_load power_kW must be a real scalar.")
        power_kW = np.float32(value)
        if not np.isfinite(power_kW) or power_kW < 0.0:
            raise ValueError("fixed_load power_kW must be finite and non-negative.")
        return cls(power_kW=power_kW)

    def metadata_values(self) -> tuple[float, float, float, float]:
        # Max power, unused capacity, temperature setpoint and deadband.
        return float(self.power_kW), 0.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            net_load_abs_kW=self.power_kW,
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def step_batch(
        blocks: tuple["BlockFixedLoad", ...],
        global_state: Any,
        device_indices: jax.Array,
        profile_values: Mapping[str, jax.Array],
    ) -> jax.Array:
        del global_state, device_indices, profile_values
        # Positive power means electricity consumed at the home meter.
        return jnp.asarray(
            [block.power_kW for block in blocks], dtype=jnp.float32
        )


FIXED_LOAD_SPEC = DeviceSpec(
    type_name="fixed_load",
    block_class=BlockFixedLoad,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=5,
    q_over_p=0.0,
)


class ResearchHEMS(HEMS):
    """HEMS with one home command, research memory, and a 5 kW constraint."""

    device_specs = (*DEVICE_SPECS, FIXED_LOAD_SPEC)

    def initial_user_state(self, key, state):
        del key, state
        return {
            "cumulative_command": jnp.zeros(
                (self.num_agents,), dtype=jnp.float32
            )
        }

    def update_user_state(
        self, key, previous_state, actions, provisional_next_state
    ):
        del key, provisional_next_state
        commands = actions
        return {
            "cumulative_command": (
                previous_state.user_state["cumulative_command"] + commands
            ).astype(jnp.float32)
        }

    def define_action_spaces(self):
        # Each home sends one command, even when it owns two batteries.
        return {agent: Box(-1.0, 1.0, (1,)) for agent in self.agents}

    def apply_actions(self, actions):
        # Repeat the home's command across all controllable devices it owns.
        return self.broadcast_agent_commands(actions)

    def get_obs(self, state, voltage_observation):
        standard = super().get_obs(state, voltage_observation)
        cap = jnp.asarray(RESEARCH_SUBSTATION_CAP_KW, dtype=jnp.float32)
        headroom = 1.0 - jnp.abs(state.substation_p_kW) / cap
        memory = state.user_state["cumulative_command"]
        observations = []
        start = 0
        for index, count in enumerate(self.agent_controllable_device_counts):
            end = start + 8 * count
            observations.append(
                jnp.concatenate(
                    (
                        standard[start:end],
                        jnp.reshape(headroom, (1,)),
                        memory[index : index + 1],
                    )
                )
            )
            start = end
        return jnp.concatenate(observations).astype(jnp.float32)

    def observation_spec(self):
        return {
            agent: ArraySpec((8 * count + 2,), np.dtype(np.float32))
            for agent, count in zip(self.agents, self.agent_controllable_device_counts)
        }

    def constraints(
        self,
        previous_state,
        actions,
        device_output,
        agent_metrics,
        power_flow_output,
        next_state,
    ):
        standard = super().constraints(
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        )
        cap = jnp.asarray(RESEARCH_SUBSTATION_CAP_KW, dtype=jnp.float32)
        margin_kW = (jnp.abs(next_state.substation_p_kW) - cap).astype(
            jnp.float32
        )
        violation_kW = jax.nn.relu(margin_kW).astype(jnp.float32)
        scale = cap * jnp.asarray(self.episode_length, dtype=jnp.float32)
        return standard.replace(
            normalised_global_violations={
                **standard.normalised_global_violations,
                "substation": violation_kW / scale,
            },
            raw_global_violations={
                **standard.raw_global_violations,
                "substation_kW": violation_kW,
            },
            normalised_global_margins={
                **standard.normalised_global_margins,
                "substation": margin_kW / scale,
            },
            raw_global_margins={
                **standard.raw_global_margins,
                "substation_kW": margin_kW,
            },
        )

    def rewards(
        self,
        previous_state,
        actions,
        device_output,
        agent_metrics,
        power_flow_output,
        next_state,
        costs,
        constraints,
    ):
        standard = super().rewards(
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
            costs,
            constraints,
        )
        commands = actions
        penalties = ACTION_PENALTY * jnp.square(commands)
        return (standard - penalties).astype(jnp.float32)


class StartupLockoutHEMS(ResearchHEMS):
    """Apply zero on the first step, then use requested actions normally."""

    def step_env(self, key, state, actions, next_episode_step):
        first_step = state.t == 0
        applied_actions = jnp.where(first_step, jnp.zeros_like(actions), actions)
        return super().step_env(
            key, state, applied_actions, next_episode_step
        )
