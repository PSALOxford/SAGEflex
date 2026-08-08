"""Static agent/device layout and typed execution-plan objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import chex
import jax.numpy as jnp
import numpy as np

from ..device_catalog import DeviceSpec


def _canonical_indices(
    values: Sequence[int] | chex.Array,
    name: str,
) -> tuple[jnp.ndarray, np.ndarray]:
    """Return matching JAX/NumPy int32 vectors for construction checks."""
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a rank-one integer array.")
    if array.size and not np.array_equal(array, array.astype(np.int32)):
        raise ValueError(f"{name} values must fit in int32.")
    array = array.astype(np.int32, copy=False)
    return jnp.asarray(array, dtype=jnp.int32), array


@dataclass(frozen=True, slots=True, eq=False)
class AgentDeviceMapping:
    """Immutable JIT-friendly index maps for ``A``, ``D``, and ``C`` rows.

    ``A`` is the number of logical agents, ``D`` includes every physical
    device, and ``C`` includes controllable devices in policy-action order.
    All public value transforms use float32 arrays and preserve trailing axes.
    """

    agent_names: tuple[str, ...]
    device_to_agent: chex.Array  # int32 (D,): device row -> agent row
    controllable_device_indices: chex.Array  # int32 (C,): control row -> device row
    # int32 (D,): device row -> control row; passive rows are -1.
    device_to_controllable_position: jnp.ndarray = field(init=False)
    # int32 (C,): control row -> agent row.
    controllable_to_agent: jnp.ndarray = field(init=False)
    # One ragged int32 vector of D rows per agent.
    agent_device_indices: tuple[jnp.ndarray, ...] = field(init=False)
    # One ragged int32 vector of C rows per agent.
    agent_controllable_positions: tuple[jnp.ndarray, ...] = field(init=False)
    # One ragged int32 vector of controllable D rows per agent.
    agent_controllable_device_indices: tuple[jnp.ndarray, ...] = field(
        init=False
    )

    def __post_init__(self) -> None:
        """Canonicalize and cross-check every static index map once."""
        if (
            not isinstance(self.agent_names, tuple)
            or not self.agent_names
            or any(
                not isinstance(name, str) or not name
                for name in self.agent_names
            )
            or len(set(self.agent_names)) != len(self.agent_names)
        ):
            raise ValueError("agent_names must be a non-empty tuple of unique strings.")

        num_agents = len(self.agent_names)
        device_to_agent, device_to_agent_np = _canonical_indices(
            self.device_to_agent,
            "device_to_agent",
        )
        num_devices = int(device_to_agent_np.size)
        if num_devices == 0:
            raise ValueError("device_to_agent must contain at least one device.")
        if np.any(device_to_agent_np < 0) or np.any(
            device_to_agent_np >= num_agents
        ):
            raise ValueError("device_to_agent contains an invalid agent index.")

        controllable_indices, controllable_indices_np = _canonical_indices(
            self.controllable_device_indices,
            "controllable_device_indices",
        )
        if controllable_indices_np.size == 0:
            raise ValueError(
                "controllable_device_indices must contain at least one device."
            )
        if (
            np.any(controllable_indices_np < 0)
            or np.any(controllable_indices_np >= num_devices)
            or np.unique(controllable_indices_np).size
            != controllable_indices_np.size
        ):
            raise ValueError(
                "controllable_device_indices must contain unique valid device rows."
            )

        num_controllable = int(controllable_indices_np.size)
        device_to_controllable = np.full(
            (num_devices,), -1, dtype=np.int32
        )
        device_to_controllable[controllable_indices_np] = np.arange(
            num_controllable, dtype=np.int32
        )
        controllable_to_agent = device_to_agent_np[controllable_indices_np]
        agent_device_indices = tuple(
            jnp.asarray(
                np.flatnonzero(device_to_agent_np == agent_idx),
                dtype=jnp.int32,
            )
            for agent_idx in range(num_agents)
        )
        agent_controllable_positions = tuple(
            jnp.asarray(
                np.flatnonzero(controllable_to_agent == agent_idx),
                dtype=jnp.int32,
            )
            for agent_idx in range(num_agents)
        )
        agent_controllable_device_indices = tuple(
            controllable_indices[positions]
            for positions in agent_controllable_positions
        )
        if any(indices.size == 0 for indices in agent_device_indices):
            raise ValueError("Every agent must own at least one device.")
        if any(indices.size == 0 for indices in agent_controllable_positions):
            raise ValueError("Every agent must own at least one controllable device.")

        object.__setattr__(self, "device_to_agent", device_to_agent)
        object.__setattr__(
            self, "controllable_device_indices", controllable_indices
        )
        object.__setattr__(
            self,
            "device_to_controllable_position",
            jnp.asarray(device_to_controllable, dtype=jnp.int32),
        )
        object.__setattr__(
            self,
            "controllable_to_agent",
            jnp.asarray(controllable_to_agent, dtype=jnp.int32),
        )
        object.__setattr__(self, "agent_device_indices", agent_device_indices)
        object.__setattr__(
            self,
            "agent_controllable_positions",
            agent_controllable_positions,
        )
        object.__setattr__(
            self,
            "agent_controllable_device_indices",
            agent_controllable_device_indices,
        )

    @property
    def num_agents(self) -> int:
        return len(self.agent_names)

    @property
    def num_devices(self) -> int:
        return int(self.device_to_agent.shape[0])

    @property
    def num_controllable_devices(self) -> int:
        return int(self.controllable_device_indices.shape[0])

    def stack_agent_dict(
        self,
        values: Mapping[str, Any],
    ) -> jnp.ndarray:
        """Stack equal-shape agent leaves into float32 ``(A, *F)``."""
        if not isinstance(values, Mapping):
            raise TypeError("values must be an agent-keyed mapping.")
        if set(values) != set(self.agent_names):
            raise ValueError(
                "Agent keys must match agent_names exactly; received "
                f"{tuple(values)}."
            )
        arrays = []
        for name in self.agent_names:
            value = values[name]
            dtype = getattr(value, "dtype", None)
            shape = getattr(value, "shape", None)
            if dtype != jnp.float32 or shape is None:
                raise ValueError(
                    f"Agent value {name!r} must be an explicit float32 array; "
                    f"received {dtype} {shape}."
                )
            arrays.append(jnp.asarray(value))
        expected_shape = arrays[0].shape
        if any(array.shape != expected_shape for array in arrays[1:]):
            raise ValueError("All agent values must have the same shape.")
        return jnp.stack(arrays, axis=0)

    def agent_array_to_dict(
        self,
        values: chex.Array,
    ) -> dict[str, jnp.ndarray]:
        """Split float32 ``(A, *F)`` rows into the static agent-key order."""
        array = self._require_float32_leading(
            values,
            "values",
            self.num_agents,
        )
        return {
            agent_name: array[agent_idx]
            for agent_idx, agent_name in enumerate(self.agent_names)
        }

    def agent_values_to_devices(
        self,
        values: chex.Array,
        *,
        device_indices: chex.Array | None = None,
    ) -> jnp.ndarray:
        """Gather float32 ``(A, *F)`` values into all or selected device rows."""
        array = self._require_float32_leading(
            values,
            "values",
            self.num_agents,
        )
        owners, _ = self._selected_owners(device_indices)
        return array[owners]

    def sum_device_values_to_agents(
        self,
        values: chex.Array,
        *,
        device_indices: chex.Array | None = None,
    ) -> jnp.ndarray:
        """Scatter-sum float32 device rows into owner-agent rows."""
        owners, num_rows = self._selected_owners(device_indices)
        array = self._require_float32_leading(values, "values", num_rows)
        output_shape = (self.num_agents, *array.shape[1:])
        return jnp.zeros(output_shape, dtype=jnp.float32).at[owners].add(array)

    def controllable_actions_to_device_buffer(
        self,
        values: chex.Array,
    ) -> jnp.ndarray:
        """Scatter float32 ``(C, 1)`` actions into a zero-filled ``(D, 1)``."""
        expected_shape = (self.num_controllable_devices, 1)
        dtype = getattr(values, "dtype", None)
        shape = getattr(values, "shape", None)
        if dtype != jnp.float32 or shape != expected_shape:
            raise ValueError(
                "controllable actions must have dtype float32 and shape "
                f"{expected_shape}; received {dtype} {shape}."
            )
        array = jnp.asarray(values)
        return jnp.zeros(
            (self.num_devices, 1), dtype=jnp.float32
        ).at[self.controllable_device_indices].set(array)

    def broadcast_agent_commands(
        self,
        actions: Mapping[str, Any],
    ) -> jnp.ndarray:
        """Broadcast one scalar command per agent into a float32 ``(D, 1)``."""
        commands = self.stack_agent_dict(actions)
        expected_shape = (self.num_agents, 1)
        if commands.shape != expected_shape:
            raise ValueError(
                "Each agent command must have shape (1,); stacked shape must be "
                f"{expected_shape}, received {commands.shape}."
            )
        controllable_commands = commands[self.controllable_to_agent]
        return self.controllable_actions_to_device_buffer(
            controllable_commands
        )

    @staticmethod
    def _require_float32_leading(
        values: chex.Array,
        name: str,
        leading_size: int,
    ) -> jnp.ndarray:
        dtype = getattr(values, "dtype", None)
        shape = getattr(values, "shape", None)
        if (
            dtype != jnp.float32
            or shape is None
            or len(shape) == 0
            or shape[0] != leading_size
        ):
            raise ValueError(
                f"{name} must have dtype float32 and leading shape "
                f"({leading_size}, ...); received {dtype} {shape}."
            )
        return jnp.asarray(values)

    def _selected_owners(
        self,
        device_indices: chex.Array | None,
    ) -> tuple[jnp.ndarray, int]:
        if device_indices is None:
            return self.device_to_agent, self.num_devices

        dtype = getattr(device_indices, "dtype", None)
        shape = getattr(device_indices, "shape", None)
        if dtype != jnp.int32 or shape is None or len(shape) != 1:
            raise ValueError("device_indices must be a rank-one int32 array.")
        try:
            concrete_indices = np.asarray(device_indices)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "device_indices must be a static array so bounds can be checked."
            ) from exc
        if (
            np.any(concrete_indices < 0)
            or np.any(concrete_indices >= self.num_devices)
            or np.unique(concrete_indices).size != concrete_indices.size
        ):
            raise ValueError(
                "device_indices must contain unique valid device rows."
            )
        indices = jnp.asarray(device_indices)
        return self.device_to_agent[indices], int(indices.shape[0])


@dataclass(frozen=True, slots=True, eq=False)
class AgentDeviceLayout:
    """Validated config and row mappings for one grouped-agent environment."""

    agent_configs: list[dict[str, Any]]
    device_configs: list[dict[str, Any]]
    mapping: AgentDeviceMapping
    requested_device_net_indices: tuple[int | None, ...]
    agent_device_types: tuple[tuple[str, ...], ...]
    agent_device_names: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True, eq=False)
class DeviceBatchPlan:
    """One exact-size homogeneous batch expanded statically during JIT tracing."""

    spec: DeviceSpec
    batched_blocks: Any | None
    device_indices: jnp.ndarray  # int32 (N_batch,)
    control_positions: jnp.ndarray  # int32 (N_batch,) or empty for passive
    # int32 (N_batch,) profile target rows, or (0,) when the spec has no schema.
    profile_target_rows: jnp.ndarray
