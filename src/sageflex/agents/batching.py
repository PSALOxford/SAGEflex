"""Exact-size policy batches and explicit parameter-sharing groups."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import EnvironmentMetadata
from sageflex.envs.types import ArraySpec, ArrayTimeStep, TimeStep


@dataclass(frozen=True, slots=True)
class ExecutionGroup:
    """One exact observation/action signature compiled as a neural batch."""

    key: str
    agent_names: tuple[str, ...]
    agent_indices: tuple[int, ...]
    parameter_set_indices: tuple[int, ...]
    num_parameter_sets: int
    observation_dim: int
    action_dim: int
    action_cardinalities: tuple[int, ...]


def parameter_group_labels(
    agent_names: tuple[str, ...],
    configured_groups: Mapping[str, str],
) -> tuple[str | None, ...]:
    """Read sharing labels in agent order; omitted agents keep separate parameters."""
    return tuple(configured_groups.get(name) for name in agent_names)


def build_execution_groups(
    metadata: EnvironmentMetadata,
    labels: tuple[str | None, ...],
) -> tuple[ExecutionGroup, ...]:
    """Group exact tensor programs without consulting physical device types."""
    grouped_indices: dict[tuple[Any, ...], list[int]] = {}
    for agent_index in range(len(metadata.agent_names)):
        observation_spec = metadata.observation_specs[agent_index]
        action_spec = metadata.action_specs[agent_index]
        signature = (
            observation_spec.shape,
            np.dtype(observation_spec.dtype).name,
            action_spec.shape,
            np.dtype(action_spec.dtype).name,
            metadata.action_cardinalities[agent_index],
        )
        grouped_indices.setdefault(signature, []).append(agent_index)

    groups: list[ExecutionGroup] = []
    for group_number, indices in enumerate(grouped_indices.values()):
        parameter_set_indices_by_key: dict[tuple[str, str], int] = {}
        parameter_set_indices: list[int] = []
        for agent_index in indices:
            agent_name = metadata.agent_names[agent_index]
            label = labels[agent_index]
            parameter_key = (
                ("agent", agent_name) if label is None else ("shared", label)
            )
            parameter_set_index = parameter_set_indices_by_key.setdefault(
                parameter_key, len(parameter_set_indices_by_key)
            )
            parameter_set_indices.append(parameter_set_index)

        first_index = indices[0]
        cardinalities = metadata.action_cardinalities[first_index]
        groups.append(
            ExecutionGroup(
                key=f"group_{group_number}",
                agent_names=tuple(metadata.agent_names[index] for index in indices),
                agent_indices=tuple(indices),
                parameter_set_indices=tuple(parameter_set_indices),
                num_parameter_sets=len(parameter_set_indices_by_key),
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


def array_policy_time_step(
    time_step: TimeStep, agent_names: tuple[str, ...]
) -> ArrayTimeStep:
    """Convert the external agent dictionaries to flat numerical policy inputs."""
    return ArrayTimeStep(
        observations=jnp.concatenate(
            tuple(time_step.observations[name] for name in agent_names), axis=-1
        ),
        rewards=jnp.stack(
            tuple(time_step.rewards[name] for name in agent_names), axis=-1
        ),
        global_observation=time_step.global_observation,
        first=time_step.first,
        terminated=time_step.terminated,
        truncated=time_step.truncated,
        discount=time_step.discount,
        costs=time_step.costs,
        constraints=time_step.constraints,
    )


def agent_action_dict(
    actions: jax.Array, metadata: EnvironmentMetadata
) -> dict[str, jax.Array]:
    """Split flat action components at the external agent-dictionary boundary."""
    offsets = np.r_[0, np.cumsum([spec.shape[0] for spec in metadata.action_specs])]
    return {
        name: actions[..., offsets[index] : offsets[index + 1]]
        for index, name in enumerate(metadata.agent_names)
    }


def group_component_indices(
    specs: tuple[ArraySpec, ...],
    groups: tuple[ExecutionGroup, ...],
) -> dict[str, np.ndarray]:
    """Resolve exact component gathers from flat agent order on the host."""
    offsets = np.r_[0, np.cumsum([spec.shape[0] for spec in specs])]
    return {
        group.key: (
            offsets[np.asarray(group.agent_indices)][:, None]
            + np.arange(specs[group.agent_indices[0]].shape[0])[None, :]
        ).astype(np.int32)
        for group in groups
    }


def group_observations(
    observations: jax.Array,
    component_indices: dict[str, np.ndarray],
) -> dict[str, jax.Array]:
    """Gather ``(*batch, sum(O))`` into ``(A_group, *batch, O_group)``."""
    return {
        key: jnp.moveaxis(observations[..., indices], -2, 0)
        for key, indices in component_indices.items()
    }


def flatten_group_actions(
    actions: dict[str, jax.Array],
    component_indices: dict[str, np.ndarray],
) -> jax.Array:
    """Arrange ``(A_group, *batch, U_group)`` in flat agent component order."""
    first = next(iter(actions.values()))
    batch_shape = first.shape[1:-1]
    component_count = sum(indices.size for indices in component_indices.values())
    flat = jnp.zeros((component_count, *batch_shape), dtype=first.dtype)
    for key, indices in component_indices.items():
        components = jnp.moveaxis(actions[key], -1, 1).reshape(-1, *batch_shape)
        flat = flat.at[indices.reshape(-1)].set(components)
    return jnp.moveaxis(flat, 0, -1)


def unstack_group_values_by_agent(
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
) -> jax.Array:
    """Restore configured agent order from exact-size scalar groups."""
    order = np.argsort(np.concatenate([group.agent_indices for group in groups]))
    grouped = jnp.concatenate(
        tuple(values_by_group[group.key] for group in groups), axis=0
    )
    return grouped[order]
