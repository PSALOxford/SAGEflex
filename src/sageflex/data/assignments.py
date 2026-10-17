"""Build ordered profile targets from agent and device ownership."""

from typing import Any

import numpy as np
import jax.numpy as jnp
from flax.core import freeze
from sageflex.envs.types import EpisodeStep, ProfileValues
from .profile_schema import ResolvedProfilePlan

from sageflex.agents.agent import AGENT_SPEC, AgentSpec
from sageflex.devices import DEVICE_SPECS
from sageflex.devices.types import DeviceSpec

from .profile_schema import ProfileRequirement, ProfileSchema, ProfileTarget


def build_profile_requirements(
    agent_configs: list[dict[str, Any]],
    device_specs: tuple[DeviceSpec, ...] = DEVICE_SPECS,
    agent_spec: AgentSpec = AGENT_SPEC,
) -> tuple[ProfileRequirement, ...]:
    """Return profile targets in agent order, then device declaration order."""
    specs_by_type = {spec.type_name: spec for spec in device_specs}
    agent_targets = []
    device_targets = {
        spec.profile_schema.group: []
        for spec in device_specs
        if spec.profile_schema is not None
    }
    device_index = 0
    for agent_index, agent_config in enumerate(agent_configs):
        agent_name = agent_config["agent_name"]
        agent_targets.append(
            ProfileTarget(
                target_index=agent_index,
                owner_index=agent_index,
                agent_name=agent_name,
                device_name=None,
                scale=_profile_scale(agent_config, agent_spec.profile_schema),
            )
        )
        for device_config in agent_config["devices"]:
            schema = specs_by_type[device_config["type"]].profile_schema
            if schema is not None:
                device_targets[schema.group].append(
                    ProfileTarget(
                        target_index=device_index,
                        owner_index=agent_index,
                        agent_name=agent_name,
                        device_name=device_config["device_name"],
                        scale=_profile_scale(device_config, schema),
                    )
                )
            device_index += 1

    requirements = [
        ProfileRequirement(
            schema=agent_spec.profile_schema,
            target_kind="agent",
            targets=tuple(agent_targets),
        )
    ]
    for spec in device_specs:
        schema = spec.profile_schema
        if schema is None or not device_targets[schema.group]:
            continue
        telemetry = spec.profile_telemetry
        has_net_demand = telemetry is not None and telemetry.net_demand_sign != 0.0
        requirements.append(
            ProfileRequirement(
                schema=schema,
                target_kind="device",
                targets=tuple(device_targets[schema.group]),
                net_demand_signal=telemetry.signal if has_net_demand else None,
                net_demand_sign=telemetry.net_demand_sign if has_net_demand else 0.0,
            )
        )
    return tuple(requirements)


def _profile_scale(config: dict[str, Any], schema: ProfileSchema) -> float:
    if schema.scale_parameter is None:
        return 1.0
    return float(np.float32(config[schema.scale_parameter]))


def gather_profile_values(
    episode_step: EpisodeStep,
    profile_plan: ResolvedProfilePlan,
) -> ProfileValues:
    """Gather source profiles (P_group,) into exact-size target leaves (N_target,).

    Source rows and scales are fixed when the profile plan is built.
    """
    groups = {}
    for group in profile_plan.groups:
        source_rows = jnp.asarray(group.source_rows, dtype=jnp.int32)
        scales = jnp.asarray(group.scales, dtype=jnp.float32)
        groups[group.group] = freeze(
            {
                signal: (
                    jnp.asarray(episode_step[group.group][signal])[source_rows] * scales
                ).astype(jnp.float32)
                for signal in group.signal_names
            }
        )
    return freeze(groups)
