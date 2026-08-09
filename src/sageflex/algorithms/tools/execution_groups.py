"""Static neural execution groups, independent of policy equations."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import EnvMetadata


@dataclass(frozen=True, slots=True)
class ExecutionGroup:
    """One exact observation/action signature compiled as a neural batch."""

    key: str
    agent_names: tuple[str, ...]
    agent_indices: tuple[int, ...]
    parameter_indices: tuple[int, ...]
    num_parameters: int
    observation_dim: int
    action_dim: int
    action_cardinalities: tuple[int, ...]


def parameter_group_labels(
    agent_names: tuple[str, ...],
    configured_groups: Mapping[str, str],
) -> tuple[str | None, ...]:
    """Validate explicit parameter sharing and align labels to agent order."""
    if not isinstance(configured_groups, Mapping):
        raise TypeError("agent_parameter_groups must be a mapping.")
    invalid_keys = tuple(
        key for key in configured_groups if not isinstance(key, str)
    )
    if invalid_keys:
        raise TypeError(
            "agent_parameter_groups keys must be agent-name strings; "
            f"received {invalid_keys}."
        )
    unknown_agents = sorted(set(configured_groups) - set(agent_names))
    if unknown_agents:
        raise ValueError(
            "agent_parameter_groups contains unknown agents: "
            f"{unknown_agents}."
        )

    labels: list[str | None] = []
    for agent_name in agent_names:
        if agent_name not in configured_groups:
            labels.append(None)
            continue
        label = configured_groups[agent_name]
        if not isinstance(label, str) or not label:
            raise ValueError(
                "agent_parameter_groups values must be non-empty strings; "
                f"received {agent_name!r}: {label!r}."
            )
        labels.append(label)
    return tuple(labels)


def _execution_signature(
    metadata: EnvMetadata,
    agent_index: int,
) -> tuple[Any, ...]:
    observation_spec = metadata.observation_specs[agent_index]
    action_spec = metadata.action_specs[agent_index]
    return (
        observation_spec.shape,
        np.dtype(observation_spec.dtype).name,
        action_spec.shape,
        np.dtype(action_spec.dtype).name,
        metadata.action_cardinalities[agent_index],
    )


def build_execution_groups(
    metadata: EnvMetadata,
    labels: tuple[str | None, ...],
) -> tuple[ExecutionGroup, ...]:
    """Group exact tensor programs without consulting physical device types."""
    if len(labels) != len(metadata.agent_names):
        raise ValueError(
            "Parameter-group labels must contain one entry per agent."
        )

    signatures: list[tuple[Any, ...]] = []
    grouped_indices: list[list[int]] = []
    label_signatures: dict[str, tuple[Any, ...]] = {}
    for agent_index, (agent_name, label) in enumerate(
        zip(metadata.agent_names, labels, strict=True)
    ):
        signature = _execution_signature(metadata, agent_index)
        if label is not None:
            previous = label_signatures.setdefault(label, signature)
            if previous != signature:
                raise ValueError(
                    f"Parameter group {label!r} spans incompatible agents; "
                    f"{agent_name!r} has a different observation or action "
                    "execution signature."
                )
        try:
            group_index = signatures.index(signature)
        except ValueError:
            signatures.append(signature)
            grouped_indices.append([])
            group_index = len(signatures) - 1
        grouped_indices[group_index].append(agent_index)

    groups: list[ExecutionGroup] = []
    for group_number, indices in enumerate(grouped_indices):
        parameter_keys: list[tuple[str, str]] = []
        parameter_indices: list[int] = []
        for agent_index in indices:
            agent_name = metadata.agent_names[agent_index]
            label = labels[agent_index]
            parameter_key = (
                ("agent", agent_name)
                if label is None
                else ("shared", label)
            )
            if parameter_key not in parameter_keys:
                parameter_keys.append(parameter_key)
            parameter_indices.append(parameter_keys.index(parameter_key))

        first_index = indices[0]
        cardinalities = metadata.action_cardinalities[first_index]
        if metadata.action_type == "discrete" and len(set(cardinalities)) > 1:
            raise ValueError(
                "Grouped PPO requires one category count within each agent's "
                f"factored discrete action; {metadata.agent_names[first_index]!r} "
                f"has {cardinalities}."
            )
        groups.append(
            ExecutionGroup(
                key=f"group_{group_number}",
                agent_names=tuple(metadata.agent_names[index] for index in indices),
                agent_indices=tuple(indices),
                parameter_indices=tuple(parameter_indices),
                num_parameters=len(parameter_keys),
                observation_dim=metadata.observation_specs[first_index].shape[0],
                action_dim=metadata.action_specs[first_index].shape[0],
                action_cardinalities=cardinalities,
            )
        )
    return tuple(groups)


def stack_execution_groups(
    values_by_agent: Mapping[str, jax.Array],
    groups: tuple[ExecutionGroup, ...],
) -> dict[str, jax.Array]:
    return {
        group.key: jnp.stack(
            tuple(values_by_agent[name] for name in group.agent_names),
            axis=0,
        )
        for group in groups
    }


def group_values_to_agent_dict(
    values_by_group: Mapping[str, jax.Array],
    groups: tuple[ExecutionGroup, ...],
) -> dict[str, jax.Array]:
    ordered: list[tuple[str, jax.Array] | None] = [None] * sum(
        len(group.agent_names) for group in groups
    )
    for group in groups:
        for local_index, (agent_index, agent_name) in enumerate(
            zip(group.agent_indices, group.agent_names, strict=True)
        ):
            ordered[agent_index] = (
                agent_name,
                values_by_group[group.key][local_index],
            )
    return {name: value for name, value in ordered}


def group_rngs(key: jax.Array, num_groups: int) -> tuple[jax.Array, ...]:
    """Preserve the established one-group random stream."""
    if num_groups == 1:
        return (key,)
    return tuple(jax.random.split(key, num_groups))


def stack_group_scalars_in_agent_order(
    values_by_group: Mapping[str, jax.Array],
    groups: tuple[ExecutionGroup, ...],
    num_agents: int,
) -> jax.Array:
    ordered: list[jax.Array | None] = [None] * num_agents
    for group in groups:
        for local_index, agent_index in enumerate(group.agent_indices):
            ordered[agent_index] = values_by_group[group.key][local_index]
    return jnp.stack(tuple(ordered), axis=0)
