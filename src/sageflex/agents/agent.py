"""Agent data requirements and device ownership."""

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any

import chex
import jax.numpy as jnp
import numpy as np

from sageflex.data.profile_schema import ProfileSchema, ProfileSignal
from sageflex.devices.types import DeviceSpec


@dataclass(frozen=True, slots=True, eq=False)
class AgentSpec:
    """Static agent-meter metadata selected by the environment build layer."""

    profile_schema: ProfileSchema


AGENT_SPEC = AgentSpec(
    profile_schema=ProfileSchema(
        group="agent",
        signals=(
            ProfileSignal("import_price", "GBP_per_kWh"),
            ProfileSignal("export_price", "GBP_per_kWh"),
        ),
    )
)


@dataclass(frozen=True, slots=True, eq=False)
class AgentDeviceMapping:
    """Immutable JIT-friendly index maps for ``A``, ``D``, and ``C`` rows.

    ``A`` is the number of logical agents, ``D`` includes every physical
    device, and ``C`` includes controllable devices in configured device order.
    All public value transforms use float32 arrays and preserve trailing axes.
    """

    agent_names: tuple[str, ...]
    device_to_agent: chex.Array  # int32 (D,): device row -> agent row
    controllable_device_indices: chex.Array  # int32 (C,): control row -> device row
    # int32 (D,): device row -> control row; passive rows are -1.
    device_to_controllable_position: jnp.ndarray = field(init=False)
    # int32 (C,): control row -> agent row.
    controllable_to_agent: jnp.ndarray = field(init=False)
    # Static ragged rows stay on the host; JAX accepts them as indexing constants.
    agent_device_indices: tuple[np.ndarray, ...] = field(init=False)
    agent_controllable_positions: tuple[np.ndarray, ...] = field(init=False)
    agent_controllable_device_indices: tuple[np.ndarray, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Build reverse ownership indices once before JAX execution."""

        num_agents = len(self.agent_names)
        device_to_agent_np = np.asarray(self.device_to_agent, dtype=np.int32)
        device_to_agent = jnp.asarray(device_to_agent_np)
        num_devices = int(device_to_agent_np.size)

        controllable_indices_np = np.asarray(
            self.controllable_device_indices, dtype=np.int32
        )
        controllable_indices = jnp.asarray(controllable_indices_np)

        num_controllable = int(controllable_indices_np.size)
        device_to_controllable = np.full((num_devices,), -1, dtype=np.int32)
        device_to_controllable[controllable_indices_np] = np.arange(
            num_controllable, dtype=np.int32
        )
        controllable_to_agent = device_to_agent_np[controllable_indices_np]
        device_rows: list[list[int]] = [[] for _ in range(num_agents)]
        for device_index, owner in enumerate(device_to_agent_np):
            device_rows[owner].append(device_index)
        control_rows: list[list[int]] = [[] for _ in range(num_agents)]
        for control_position, owner in enumerate(controllable_to_agent):
            control_rows[owner].append(control_position)
        agent_device_indices = tuple(
            np.asarray(rows, dtype=np.int32) for rows in device_rows
        )
        agent_controllable_positions = tuple(
            np.asarray(rows, dtype=np.int32) for rows in control_rows
        )
        agent_controllable_device_indices = tuple(
            controllable_indices_np[positions]
            for positions in agent_controllable_positions
        )

        object.__setattr__(self, "device_to_agent", device_to_agent)
        object.__setattr__(self, "controllable_device_indices", controllable_indices)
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

    def stack_agent_dict(self, values: Mapping[str, Any]) -> jnp.ndarray:
        """Stack equal-shape agent leaves in the declared agent order."""
        return jnp.stack(
            [jnp.asarray(values[name]) for name in self.agent_names], axis=0
        )

    def agent_array_to_dict(self, values: chex.Array) -> dict[str, jnp.ndarray]:
        """Split agent rows without changing their order or trailing axes."""
        array = jnp.asarray(values)
        return {name: array[index] for index, name in enumerate(self.agent_names)}

    def agent_values_to_devices(
        self,
        values: chex.Array,
        *,
        device_indices: chex.Array | None = None,
    ) -> jnp.ndarray:
        """Gather agent values into all or selected device rows."""
        owners = self.device_to_agent
        if device_indices is not None:
            owners = owners[device_indices]
        return jnp.asarray(values)[owners]

    def sum_device_values_to_agents(
        self,
        values: chex.Array,
        *,
        device_indices: chex.Array | None = None,
    ) -> jnp.ndarray:
        """Sum device rows by owner, preserving trailing axes."""
        owners = self.device_to_agent
        if device_indices is not None:
            owners = owners[device_indices]
        array = jnp.asarray(values)
        return (
            jnp.zeros((self.num_agents, *array.shape[1:]), dtype=jnp.float32)
            .at[owners]
            .add(array)
        )


@dataclass(frozen=True, slots=True, eq=False)
class AgentDeviceLayout:
    """Configuration and row mappings for one grouped-agent environment."""

    agent_configs: list[dict[str, Any]]
    device_configs: list[dict[str, Any]]
    mapping: AgentDeviceMapping
    requested_device_net_indices: tuple[int | None, ...]
    agent_device_types: tuple[tuple[str, ...], ...]
    agent_device_names: tuple[tuple[str, ...], ...]


def build_agent_device_layout(
    agent_configs: list[dict[str, Any]],
    action_type: str,
    discrete_action_bins: int,
    device_specs: tuple[DeviceSpec, ...],
) -> AgentDeviceLayout:
    """Build the agent/device layout and fill action defaults."""

    specs_by_type = {spec.type_name: spec for spec in device_specs}

    complete_agent_configs: list[dict[str, Any]] = []
    device_configs: list[dict[str, Any]] = []
    agent_names: list[str] = []
    requested_net_indices: list[int | None] = []
    agent_device_types: list[tuple[str, ...]] = []
    agent_device_names: list[tuple[str, ...]] = []
    device_to_agent: list[int] = []
    controllable_device_indices: list[int] = []

    for agent_index, agent_config in enumerate(agent_configs):
        agent_name = agent_config["agent_name"]
        agent_names.append(agent_name)

        raw_devices = agent_config["devices"]

        complete_devices: list[dict[str, Any]] = []
        owned_types: list[str] = []
        owned_names: list[str] = []
        for raw_device_config in raw_devices:
            device_config = dict(raw_device_config)
            device_type = device_config["type"]
            spec = specs_by_type[device_type]
            device_name = device_config["device_name"]

            device_config["type"] = device_type
            device_config["device_name"] = device_name
            device_index = len(device_configs)
            if spec.controllable:
                device_config["action_type"] = action_type
                device_config["discrete_action_bins"] = discrete_action_bins
                action_dim = device_config.get("action_dim", 1)
                device_config["action_dim"] = action_dim
                controllable_device_indices.append(device_index)

            complete_devices.append(dict(device_config))
            device_configs.append(device_config)
            owned_types.append(device_type)
            owned_names.append(device_name)
            device_to_agent.append(agent_index)
            requested = device_config.get("net_index")
            requested_net_indices.append(None if requested is None else int(requested))

        complete_agent_configs.append(
            {"agent_name": agent_name, "devices": complete_devices}
        )
        agent_device_types.append(tuple(owned_types))
        agent_device_names.append(tuple(owned_names))

    mapping = AgentDeviceMapping(
        agent_names=tuple(agent_names),
        device_to_agent=tuple(device_to_agent),
        controllable_device_indices=tuple(controllable_device_indices),
    )
    return AgentDeviceLayout(
        agent_configs=complete_agent_configs,
        device_configs=device_configs,
        mapping=mapping,
        requested_device_net_indices=tuple(requested_net_indices),
        agent_device_types=tuple(agent_device_types),
        agent_device_names=tuple(agent_device_names),
    )
