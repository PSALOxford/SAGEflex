"""Host-side construction for SAGEflex environments.

This module resolves Python configuration into immutable, exact-size runtime
metadata. It performs no environment transitions; repeated JAX execution lives
in :mod:`sageflex.envs.grid_env`.
"""

from __future__ import annotations

from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.env_tools.spaces import Space
from sageflex.devices.types import DeviceSpec
from sageflex.agents.agent import build_agent_device_layout
from sageflex.env_tools.device_batching import DeviceBatchPlan
from sageflex.networks.api import NetworkBlock

from sageflex.env_tools.numeric_bounds import (
    initialize_observation_normalisation,
    initialize_runtime_numeric_bounds,
)
from sageflex.envs.types import (
    ArraySpec,
    BlockBatchSignature,
    BlockLeafSignature,
    DeviceActionSignature,
)


STANDARD_PHYSICAL_STATE_FIELDS = (
    "stored_energy_kWh",
    "indoor_temperature_degC",
    "previous_generator_power_kW",
)


def initialize_environment(
    env,
    agent_configs: list[dict[str, Any]] | None = None,
    hours: int = 24,
    dt: float = 0.25,
    data_split: str = "train",
    network_seed: int = 42,
    network_name: str = "ieee13",
    environment_parameters: Any = None,
    action_type: str = "continuous",
    discrete_action_bins: int = 5,
    episode_provider: BaseEpisodeProvider | None = None,
    network: NetworkBlock | None = None,
):

    hours, dt = float(hours), float(dt)
    episode_length = round(hours / dt)
    network_seed = int(network_seed)
    device_specs = env.device_specs
    agent_spec = env.agent_spec
    env.device_specs = device_specs
    env.agent_spec = agent_spec
    layout = build_agent_device_layout(
        agent_configs,
        action_type,
        discrete_action_bins,
        device_specs,
    )
    env.profile_seed = network_seed
    env.agent_configs_complete = layout.agent_configs
    env.agent_configs = env.agent_configs_complete
    env.device_configs = layout.device_configs
    env.requested_device_net_indices = layout.requested_device_net_indices
    env.agent_device_types = layout.agent_device_types
    env.agent_device_names = layout.agent_device_names
    env.mapping = layout.mapping
    env.num_agents = env.mapping.num_agents
    env.agents = list(env.mapping.agent_names)
    env.device_to_agent = env.mapping.device_to_agent
    env.controllable_indices = env.mapping.controllable_device_indices
    env.num_controllable_devices = env.mapping.num_controllable_devices
    env.controllable_indices_list = tuple(
        int(index) for index in env.mapping.controllable_device_indices.tolist()
    )
    env.agent_device_indices_jax = env.mapping.agent_device_indices
    env.agent_controllable_device_indices_jax = (
        env.mapping.agent_controllable_device_indices
    )
    env.agent_device_indices = tuple(
        tuple(int(index) for index in indices.tolist())
        for indices in env.mapping.agent_device_indices
    )
    env.meter_bus_indices = [
        next(
            (
                env.requested_device_net_indices[index]
                for index in indices
                if env.requested_device_net_indices[index] is not None
            ),
            None,
        )
        for indices in env.agent_device_indices
    ]
    env.agent_controllable_device_indices = tuple(
        tuple(int(index) for index in indices.tolist())
        for indices in env.mapping.agent_controllable_device_indices
    )
    env.agent_controllable_device_counts = tuple(
        int(positions.shape[0])
        for positions in env.mapping.agent_controllable_positions
    )

    env.environment_parameters = env._resolve_environment_parameters(
        environment_parameters, network_name
    )
    env.dt = dt
    env.data_split = data_split
    env.hours = hours
    env.episode_length = episode_length
    # float32 scalar. Precompute once so every observation avoids CUDA's
    # approximate division and shares the same horizon normalization.
    env.inverse_episode_length = jnp.asarray(
        np.float32(1.0) / np.float32(episode_length),
        dtype=jnp.float32,
    )
    env.network_seed = network_seed
    env.network_name = network_name
    env.action_type = action_type
    env.episode_provider = episode_provider
    env._protocol_specs: (
        tuple[
            dict[str, ArraySpec],
            Any,
            Any,
        ]
        | None
    ) = None

    configure_device_catalog(env)

    env.num_devices = len(env.device_configs)
    initialize_devices(env, env.device_configs, env.action_type)
    initialize_profile_statistics(env)
    env.build_network(
        network_name=network_name,
        network_seed=network_seed,
        hours=hours,
        dt=dt,
        environment_parameters=env.environment_parameters,
        network=network,
    )
    publish_grouped_interface(env, env.network.meter_to_bus[env.device_to_agent])


def configure_device_catalog(env) -> None:
    """Build device and constraint lookup tables."""
    device_specs = env.device_specs

    constraint_by_name = {
        constraint.name: constraint
        for spec in device_specs
        for constraint in spec.constraints
    }

    env.device_specs = device_specs
    env.device_specs_by_type = {spec.type_name: spec for spec in env.device_specs}
    env.supported_device_types = tuple(env.device_specs_by_type)
    env.controllable_device_types = tuple(
        spec.type_name for spec in env.device_specs if spec.controllable
    )
    env.non_controllable_device_types = tuple(
        spec.type_name for spec in env.device_specs if not spec.controllable
    )
    env.physical_state_fields = STANDARD_PHYSICAL_STATE_FIELDS
    env.agent_constraint_specs = tuple(constraint_by_name.values())
    env.constraint_index = {
        constraint.name: constraint_index
        for constraint_index, constraint in enumerate(env.agent_constraint_specs)
    }
    env.num_agent_constraints = len(env.agent_constraint_specs)


def publish_grouped_interface(
    env,
    device_net_indices: chex.Array,
) -> None:
    """Publish common algorithm, plotting, and constraint metadata."""
    env.device_net_indices = jnp.asarray(device_net_indices, dtype=jnp.int32)
    device_buses = np.asarray(device_net_indices, dtype=np.int32)
    device_owners = np.asarray(env.device_to_agent, dtype=np.int32)

    device_type_codes = np.asarray(
        [
            env.device_specs_by_type[device_type].type_code
            for device_type in env.device_types_list
        ],
        dtype=np.int32,
    )
    env.device_type_codes = jnp.asarray(device_type_codes)
    env.device_q_over_p = jnp.asarray(
        [
            env.device_specs_by_type[device_type].q_over_p
            for device_type in env.device_types_list
        ],
        dtype=jnp.float32,
    )
    env.action_spaces = env.define_action_spaces()
    env.agent_net_indices = tuple(
        device_buses[indices] for indices in env.mapping.agent_device_indices
    )
    env.agent_type_codes = tuple(
        device_type_codes[indices]
        for indices in env.mapping.agent_controllable_device_indices
    )
    env.agent_types_list = [
        "+".join(
            device_type
            for device_type in device_types
            if env.device_specs_by_type[device_type].controllable
        )
        for device_types in env.agent_device_types
    ]
    env.device_owner_names = [
        env.agents[int(device_owners[device_index])]
        for device_index in range(env.num_devices)
    ]
    env.device_local_names = [config["device_name"] for config in env.device_configs]
    env.device_display_names = [
        f"{env.device_owner_names[device_index]} | "
        f"{env.device_local_names[device_index]}"
        for device_index in range(env.num_devices)
    ]
    env.agent_constraint_names = [
        constraint.name for constraint in env.agent_constraint_specs
    ]
    # Static bool (A, K): ownership/type layout fixes applicability for the
    # lifetime of a compiled environment.
    agent_constraint_applicability = np.zeros(
        (env.num_agents, env.num_agent_constraints),
        dtype=np.bool_,
    )
    for device_index, device_type in enumerate(env.device_types_list):
        owner = device_owners[device_index]
        for constraint in env.device_specs_by_type[device_type].constraints:
            agent_constraint_applicability[
                owner,
                env.constraint_index[constraint.name],
            ] = True
    env.agent_constraint_applicability = jnp.asarray(agent_constraint_applicability)
    env.agent_constraint_denoms = {
        constraint.name: max(
            1,
            sum(
                env.device_type_counts[spec.type_name]
                for spec in env.device_specs
                if any(binding.name == constraint.name for binding in spec.constraints)
            ),
        )
        for constraint in env.agent_constraint_specs
    }
    for agent_index, device_indices in enumerate(env.agent_device_indices):
        for device_position, device_index in enumerate(device_indices):
            env.agent_configs[agent_index]["devices"][device_position]["net_index"] = (
                int(device_buses[device_index])
            )


def profile_target_rows(
    env,
    spec: DeviceSpec,
    device_indices: list[int],
) -> jnp.ndarray:
    """Map one typed batch to its exact rows in ``State.profile_values``."""
    schema = spec.profile_schema
    if schema is None:
        return jnp.empty((0,), dtype=jnp.int32)
    profile_group = env.episode_provider.profile_plan.group(schema.group)
    row_by_device_index = {
        int(device_index): target_row
        for target_row, device_index in enumerate(profile_group.target_indices)
    }
    rows = [row_by_device_index[index] for index in device_indices]
    return jnp.asarray(rows, dtype=jnp.int32)


def initialize_devices(
    env,
    device_configs: list[dict[str, Any]],
    action_type: str,
) -> None:
    """Build devices and freeze exact-size typed execution plans."""
    capacity_scale = float(getattr(env.environment_parameters, "capacity_scale", 1.0))
    device_instances: list[Any] = []
    instances_by_type: dict[str, list[tuple[int, Any]]] = {
        spec.type_name: [] for spec in env.device_specs
    }
    device_types: list[str] = []
    metadata: list[tuple[float, float, float, float]] = []
    device_local_cost_bounds: list[float] = []
    net_load_power_bounds: list[float] = []
    raw_constraint_bounds: list[np.ndarray] = []
    normalised_constraint_bounds: list[np.ndarray] = []
    controllable_action_spaces: list[Space] = []
    action_signature_by_device: dict[int, DeviceActionSignature] = {}

    for device_index, config in enumerate(device_configs):
        device_type = config["type"]
        spec = env.device_specs_by_type[device_type]
        block = spec.block_class.from_config(
            config,
            dt=env.dt,
            episode_length=env.episode_length,
            capacity_scale=capacity_scale,
            default_action_type=action_type,
        )
        device_instances.append(block)
        instances_by_type[device_type].append((device_index, block))
        device_types.append(device_type)
        if spec.controllable:
            action_space = block.get_action_space()
            action_dim = config["action_dim"]
            category_counts = (
                ()
                if action_type == "continuous"
                else (config["discrete_action_bins"],) * action_dim
            )
            action_signature = (action_type, action_dim, category_counts)
            controllable_action_spaces.append(action_space)
            action_signature_by_device[device_index] = action_signature
        metadata.append(
            tuple(
                float(np.asarray(value, dtype=np.float32))
                for value in block.metadata_values()
            )
        )
        numeric_bounds = block.numeric_bounds()
        validated_bounds: list[float] = []
        for field_name in (
            "net_load_abs_kW",
            "local_cost_abs",
        ):
            value = np.asarray(getattr(numeric_bounds, field_name))
            scalar = float(value)
            validated_bounds.append(scalar)
        net_load_power_bounds.append(validated_bounds[0])
        device_local_cost_bounds.append(validated_bounds[1])

        raw_row = np.zeros((env.num_agent_constraints,), dtype=np.float32)
        normalised_row = np.zeros((env.num_agent_constraints,), dtype=np.float32)
        for bound in numeric_bounds.constraints:
            for field_name, row in (
                ("raw_violation_max", raw_row),
                ("normalised_violation_max", normalised_row),
            ):
                value = np.asarray(getattr(bound, field_name))
                scalar = float(value)
                row[env.constraint_index[bound.name]] = value
        raw_constraint_bounds.append(raw_row)
        normalised_constraint_bounds.append(normalised_row)

    env.all_device_instances = tuple(device_instances)
    env.controllable_action_spaces = tuple(controllable_action_spaces)
    env.controllable_action_dims = tuple(
        action_signature_by_device[device_index][1]
        for device_index in env.controllable_indices_list
    )
    env.agent_action_dims = tuple(
        sum(
            env.controllable_action_dims[int(position)]
            for position in positions.tolist()
        )
        for positions in env.mapping.agent_controllable_positions
    )
    action_offsets_wide = np.concatenate(
        (
            np.asarray([0], dtype=np.int64),
            np.cumsum(
                np.asarray(env.controllable_action_dims, dtype=np.int64),
                dtype=np.int64,
            ),
        )
    )
    action_offsets = action_offsets_wide.astype(np.int32)
    env.controllable_action_offsets = tuple(int(value) for value in action_offsets)
    env.num_action_components = int(action_offsets[-1])
    component_owners = np.repeat(
        np.asarray(env.mapping.controllable_to_agent, dtype=np.int32),
        np.asarray(env.controllable_action_dims, dtype=np.int32),
    )
    env.action_component_to_agent = jnp.asarray(
        component_owners,
        dtype=jnp.int32,
    )
    env.device_types_list = device_types
    env.device_local_cost_bounds = np.asarray(
        device_local_cost_bounds, dtype=np.float32
    )
    env.net_load_power_bounds = np.asarray(net_load_power_bounds, dtype=np.float32)
    env.device_raw_constraint_bounds = np.stack(raw_constraint_bounds, axis=0).astype(
        np.float32, copy=False
    )
    env.device_normalised_constraint_bounds = np.stack(
        normalised_constraint_bounds, axis=0
    ).astype(np.float32, copy=False)
    env.device_q_over_p_bounds = np.asarray(
        [
            env.device_specs_by_type[device_type].q_over_p
            for device_type in device_types
        ],
        dtype=np.float32,
    )
    metadata_array = jnp.asarray(metadata, dtype=jnp.float32)
    env.max_power_list = metadata_array[:, 0]
    env.capacity_list = metadata_array[:, 1]
    env.hp_setpoint_list = metadata_array[:, 2]
    env.hp_deadband_list = metadata_array[:, 3]
    controllable_max_power = np.asarray(
        [metadata[device_index][0] for device_index in env.controllable_indices_list],
        dtype=np.float64,
    )
    mean_power_scale = max(float(np.mean(controllable_max_power)), 1.0e-6)
    env.mean_power_scale = jnp.asarray(mean_power_scale, dtype=jnp.float32)
    env.device_indices_by_type = {
        spec.type_name: jnp.asarray(
            [device_index for device_index, _ in instances_by_type[spec.type_name]],
            dtype=jnp.int32,
        )
        for spec in env.device_specs
    }
    env.device_type_counts = {
        device_type: int(indices.shape[0])
        for device_type, indices in env.device_indices_by_type.items()
    }

    build_device_batch_plans(env, instances_by_type, action_signature_by_device)
    cache_initial_state_metadata(env)


def build_device_batch_plans(
    env,
    instances_by_type: dict[str, list[tuple[int, Any]]],
    action_signature_by_device: dict[int, DeviceActionSignature],
) -> None:
    """Group compatible blocks without padding physical state or actions."""
    plans: list[DeviceBatchPlan] = []
    for spec in env.device_specs:
        typed_instances = instances_by_type[spec.type_name]
        if not typed_instances:
            continue
        if not spec.controllable:
            typed_device_indices = [device_index for device_index, _ in typed_instances]
            indices = jnp.asarray(typed_device_indices, dtype=jnp.int32)
            plans.append(
                DeviceBatchPlan(
                    spec=spec,
                    batched_blocks=tuple(block for _, block in typed_instances),
                    device_indices=indices,
                    control_positions=jnp.empty((0,), dtype=jnp.int32),
                    action_positions=jnp.empty(
                        (len(typed_device_indices), 0),
                        dtype=jnp.int32,
                    ),
                    profile_target_rows=profile_target_rows(
                        env,
                        spec,
                        typed_device_indices,
                    ),
                )
            )
            continue

        # Flax static fields are PyTreeDef metadata. Split variants instead
        # of padding or rejecting valid heterogeneous execution settings.
        variant_groups: list[tuple[BlockBatchSignature, list[tuple[int, Any]]]] = []
        for typed_device in typed_instances:
            signature = controllable_block_signature(
                spec,
                typed_device[1],
                action_signature_by_device[typed_device[0]],
            )
            for existing_signature, group in variant_groups:
                if signature == existing_signature:
                    group.append(typed_device)
                    break
            else:
                variant_groups.append((signature, [typed_device]))

        for _, group in variant_groups:
            typed_device_indices = [device_index for device_index, _ in group]
            indices = jnp.asarray(typed_device_indices, dtype=jnp.int32)
            positions = jnp.asarray(
                env.mapping.device_to_controllable_position[indices],
                dtype=jnp.int32,
            )
            action_dim = action_signature_by_device[typed_device_indices[0]][1]
            action_positions = jnp.asarray(
                np.stack(
                    [
                        np.arange(
                            env.controllable_action_offsets[int(position)],
                            env.controllable_action_offsets[int(position)] + action_dim,
                            dtype=np.int32,
                        )
                        for position in np.asarray(positions)
                    ],
                    axis=0,
                ),
                dtype=jnp.int32,
            )
            blocks = [block for _, block in group]
            batched_blocks = jax.tree_util.tree_map(stack_device_parameters, *blocks)
            plans.append(
                DeviceBatchPlan(
                    spec=spec,
                    batched_blocks=batched_blocks,
                    device_indices=indices,
                    control_positions=positions,
                    action_positions=action_positions,
                    profile_target_rows=profile_target_rows(
                        env,
                        spec,
                        typed_device_indices,
                    ),
                )
            )

    env.passive_device_batch_plans = tuple(
        plan for plan in plans if not plan.spec.controllable
    )
    env.controllable_device_batch_plans = tuple(
        plan for plan in plans if plan.spec.controllable
    )
    # Execution has two explicit phases. Catalog order is preserved within
    # each phase even when a custom passive type is appended after a
    # controllable type in the selected environment logic.
    env.device_batch_plans = (
        *env.passive_device_batch_plans,
        *env.controllable_device_batch_plans,
    )
    env.device_plans_by_type = {
        spec.type_name: tuple(
            plan
            for plan in env.device_batch_plans
            if plan.spec.type_name == spec.type_name
        )
        for spec in env.device_specs
    }


def stack_device_parameters(*parameters) -> jax.Array:
    """Stack host parameter values, preserving JAX's weak-scalar promotion."""
    stacked = np.stack(parameters)
    if all(jax.typeof(parameter).weak_type for parameter in parameters):
        return jnp.full(stacked.shape, parameters[0]).at[...].set(stacked)
    return jnp.asarray(stacked)


def controllable_block_signature(
    spec: DeviceSpec,
    block: Any,
    action_signature: DeviceActionSignature,
) -> BlockBatchSignature:
    """Return the exact PyTree and dynamic-leaf contract for batching."""
    leaves, tree_def = jax.tree_util.tree_flatten(block)
    leaf_signature: list[BlockLeafSignature] = []
    for leaf in leaves:
        parameter = jax.typeof(leaf)
        dtype = jax.dtypes.canonicalize_dtype(parameter.dtype)
        leaf_signature.append((tuple(parameter.shape), str(dtype)))
    return tree_def, tuple(leaf_signature), action_signature


def cache_initial_state_metadata(env) -> None:
    """Build float32 ``(D,)`` initial values and bounds from block hooks."""
    initial = {
        field: jnp.zeros((env.num_devices,), dtype=jnp.float32)
        for field in env.physical_state_fields
    }
    lower = {field: values for field, values in initial.items()}
    upper = {field: values for field, values in initial.items()}
    perturbation_span = {field: values for field, values in initial.items()}

    for plan in env.controllable_device_batch_plans:
        field = plan.spec.state_field
        values = jax.vmap(plan.spec.block_class.initial_state_bounds, in_axes=(0,))(
            plan.batched_blocks
        )
        lower_host = np.asarray(values[1], dtype=np.float32)
        upper_host = np.asarray(values[2], dtype=np.float32)
        scale_host = np.asarray(values[3], dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            state_span = np.subtract(
                upper_host,
                lower_host,
                dtype=np.float32,
            )
            scaled_span = np.multiply(
                state_span,
                scale_host,
                dtype=np.float32,
            )
        initial[field] = initial[field].at[plan.device_indices].set(values[0])
        lower[field] = lower[field].at[plan.device_indices].set(values[1])
        upper[field] = upper[field].at[plan.device_indices].set(values[2])
        perturbation_span[field] = (
            perturbation_span[field]
            .at[plan.device_indices]
            .set(jnp.asarray(scaled_span, dtype=jnp.float32))
        )

    env.initial_state_values = initial
    env.state_lower_bounds = lower
    env.state_upper_bounds = upper
    # Each value is float32 (D,) and already includes ``(upper-lower)``.
    env.state_perturbation_spans = perturbation_span


def initialize_profile_statistics(env) -> None:
    """Build observation scales and power bounds from training statistics."""
    episode_split = "train" if env.data_split == "train" else "test"
    env.split_episode_count = env.episode_provider.get_split_episode_count(
        episode_split
    )
    statistics = env.episode_provider.get_normalization_stats("train")
    env.import_price_min = jnp.asarray(statistics["import_price_min"])
    env.import_price_max = jnp.asarray(statistics["import_price_max"])
    env.export_price_min = jnp.asarray(statistics["export_price_min"])
    env.export_price_max = jnp.asarray(statistics["export_price_max"])
    env.net_demand_min = jnp.asarray(statistics["net_demand_min"])
    env.net_demand_max = jnp.asarray(statistics["net_demand_max"])
    env.outdoor_temp_min = jnp.asarray(statistics["outdoor_temp_min"])
    env.outdoor_temp_max = jnp.asarray(statistics["outdoor_temp_max"])
    initialize_observation_normalisation(env)
    initialize_runtime_numeric_bounds(env)
