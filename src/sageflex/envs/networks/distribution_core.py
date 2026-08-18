"""Numerical core for the built-in three-phase distribution network."""

from __future__ import annotations

import operator

import chex
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from ...networks.Network_3ph_pf_jax import Network_3ph_jax


@struct.dataclass
class DistributionSolve:
    """Raw solver outputs consumed by ``DistributionNetwork``."""

    bus_voltage_pu: chex.Array  # float32 (N_phase,)
    line_current_A: chex.Array  # float32 (N_line, 3)
    meter_voltage_pu: chex.Array  # float32 (A,)
    slack_p_kW: chex.Array  # float32 scalar
    slack_q_kVAr: chex.Array  # float32 scalar
    residual: chex.Array  # float32 scalar
    iterations: chex.Array  # int32 scalar


@struct.dataclass
class DistributionNetworkCore:
    """Three-phase feeder topology and pure power-flow execution."""

    network_name: str = struct.field(pytree_node=False, default="ieee13")
    feeder_base_load_scale: float = struct.field(
        pytree_node=False,
        default=0.2,
    )
    v_min: float = struct.field(pytree_node=False, default=0.95)
    v_max: float = struct.field(pytree_node=False, default=1.05)
    line_amp_limit: float = struct.field(pytree_node=False, default=300.0)
    episode_length: int = struct.field(pytree_node=False, default=48)
    pf_model: object = struct.field(pytree_node=False, default=None)

    base_sl: chex.Array | None = None
    base_sw: chex.Array | None = None
    base_sd: chex.Array | None = None
    v_slack: float = 1.0
    agent_net_indices: chex.Array | None = None  # int32 (A,)
    agent_is_wye: chex.Array | None = None  # float32 (A,)
    agent_is_del: chex.Array | None = None  # float32 (A,)
    agent_connection_type: chex.Array | None = None  # float32 (A,)
    agent_voltage_sensitivity: chex.Array | None = None  # float32 (A,)
    energised_phase_indices: chex.Array | None = None  # int32 (N_energised,)
    fixed_demand_indices: chex.Array | None = None  # int32 (N_fixed,)

    @classmethod
    def create(
        cls,
        *,
        network_name: str,
        num_devices: int,
        seed: int,
        v_min: float,
        v_max: float,
        i_limit: float,
        episode_length: int,
        feeder_base_load_scale: float,
        agent_net_indices: list[int | None],
    ) -> "DistributionNetworkCore":
        """Build feeder arrays and resolve meter placement outside JIT."""
        pf_model = Network_3ph_jax(network_name=network_name)
        pf_model.vmin = v_min
        pf_model.vmax = v_max
        s_loads, s_wye, s_del = pf_model.get_zbus_pf_inps_from_bus_df()
        base_sl = jax.device_put(s_loads * feeder_base_load_scale)
        base_sw = jax.device_put(s_wye * feeder_base_load_scale)
        base_sd = jax.device_put(s_del * feeder_base_load_scale)

        valid_indices = np.flatnonzero(
            np.abs(pf_model.Y.diagonal()) > 1.0e-5
        ).tolist()
        if network_name == "ieee123":
            valid_indices = [
                index
                for index in valid_indices
                if np.abs(s_loads[index]) > 1.0e-3
            ]
        valid_index_set = set(valid_indices)

        if len(agent_net_indices) != num_devices:
            raise ValueError(
                f"agent_net_indices must have length {num_devices}, got "
                f"{len(agent_net_indices)}."
            )
        chosen_indices: list[int | None] = [None] * num_devices
        missing_positions: list[int] = []
        for meter_index, requested_index in enumerate(agent_net_indices):
            if requested_index is None:
                missing_positions.append(meter_index)
                continue
            if isinstance(requested_index, bool):
                raise TypeError(
                    f"agent_net_indices[{meter_index}] must be an integer, "
                    "not bool."
                )
            try:
                network_index = operator.index(requested_index)
            except TypeError as error:
                raise TypeError(
                    f"agent_net_indices[{meter_index}] must be an integer; "
                    f"received {requested_index!r}."
                ) from error
            if network_index not in valid_index_set:
                raise ValueError(
                    f"Invalid net_index={network_index} for meter "
                    f"{meter_index} on network {network_name}."
                )
            chosen_indices[meter_index] = int(network_index)

        rng = np.random.RandomState(seed)
        if missing_positions:
            sampled = rng.choice(
                valid_indices,
                size=len(missing_positions),
                replace=len(valid_indices) < len(missing_positions),
            )
            for meter_index, network_index in zip(missing_positions, sampled):
                chosen_indices[meter_index] = int(network_index)

        chosen = np.asarray(chosen_indices, dtype=np.int32)
        meter_to_bus = jax.device_put(jnp.asarray(chosen, dtype=jnp.int32))
        connections = pf_model.bus_df["connect"].values
        connection_by_phase = {
            (bus_index - 1) * 3 + phase: connections[bus_index]
            for bus_index in range(1, len(pf_model.bus_df))
            for phase in range(3)
        }
        is_wye_np = np.asarray(
            [connection_by_phase.get(index, "Y") == "Y" for index in chosen]
        )
        is_del_np = np.logical_not(is_wye_np)
        is_wye = jax.device_put(jnp.asarray(is_wye_np, dtype=jnp.float32))
        is_del = jax.device_put(jnp.asarray(is_del_np, dtype=jnp.float32))

        phase_number = chosen % 3 + 1
        connection_type = phase_number + 3 * is_del_np
        agent_connection_type = jax.device_put(
            jnp.asarray(connection_type / 6.0, dtype=jnp.float32)
        )

        # The legacy linear model is setup once only to expose voltage
        # sensitivity metadata; runtime solves use the nonlinear model below.
        flat_voltage = jnp.tile(pf_model.vs_pattern_jax, len(pf_model.bus_df))
        flat_power = jnp.zeros(
            (len(pf_model.bus_df) - 1) * 3,
            dtype=jnp.complex128,
        )
        pf_model.linear_model_setup(
            np.asarray(flat_voltage),
            np.asarray(flat_power),
            np.asarray(flat_power),
        )
        k_wye = np.diag(pf_model.K_wye[:, : pf_model.K_wye.shape[0]])
        k_del = np.diag(pf_model.K_del[:, : pf_model.K_del.shape[0]])
        sensitivity = np.where(is_wye_np, k_wye[chosen], k_del[chosen])

        energised_phase_indices = jnp.flatnonzero(
            jnp.abs(jnp.diag(pf_model.Y)) >= 1.0e-6
        ).astype(jnp.int32)
        fixed_demand_indices = jax.device_put(
            jnp.asarray(
                np.flatnonzero(
                    np.abs(s_loads) + np.abs(s_wye) + np.abs(s_del) > 1.0e-6
                ),
                dtype=jnp.int32,
            )
        )
        return cls(
            network_name=network_name,
            feeder_base_load_scale=feeder_base_load_scale,
            v_min=v_min,
            v_max=v_max,
            line_amp_limit=i_limit,
            episode_length=episode_length,
            pf_model=pf_model,
            base_sl=base_sl,
            base_sw=base_sw,
            base_sd=base_sd,
            v_slack=pf_model.Vslack_ph,
            agent_net_indices=meter_to_bus,
            agent_is_wye=is_wye,
            agent_is_del=is_del,
            agent_connection_type=agent_connection_type,
            agent_voltage_sensitivity=jax.device_put(
                jnp.asarray(sensitivity, dtype=jnp.float32)
            ),
            energised_phase_indices=energised_phase_indices,
            fixed_demand_indices=fixed_demand_indices,
        )

    def step(
        self,
        meter_loads_va: chex.Array,
        fixed_demand_scale: chex.Array | None = None,
        *,
        distribution_pf_mode: str,
    ) -> DistributionSolve:
        """Solve complex import-positive meter loads, shape ``complex64 (A,)``."""
        if fixed_demand_scale is None:
            fixed_demand_scale = jnp.ones(
                (int(self.fixed_demand_indices.shape[0]),),
                dtype=jnp.float32,
            )
        base_multiplier = jnp.ones(self.base_sl.shape, dtype=jnp.float32).at[
            self.fixed_demand_indices
        ].set(fixed_demand_scale)
        total_load = (self.base_sl * base_multiplier).at[
            self.agent_net_indices
        ].add(meter_loads_va)
        wye_load = (self.base_sw * base_multiplier).at[self.agent_net_indices].add(
            meter_loads_va * self.agent_is_wye
        )
        delta_load = (self.base_sd * base_multiplier).at[
            self.agent_net_indices
        ].add(
            meter_loads_va * self.agent_is_del
        )
        if distribution_pf_mode == "forward":
            outputs = self.pf_model.zbus_pf_jax(
                total_load,
                wye_load,
                delta_load,
            )
        elif distribution_pf_mode == "implicit_bicgstab":
            outputs = self.pf_model.zbus_pf_jax_imp(
                total_load,
                wye_load,
                delta_load,
                # The raw solver retains this historical private selector;
                # its custom-VJP linear solve uses BiCGSTAB.
                method="gmres_solver",
            )
        elif distribution_pf_mode == "unrolled":
            outputs = self.pf_model.zbus_pf_jax_imp(
                total_load,
                wye_load,
                delta_load,
                method="direct_unfold",
            )
        else:  # Construction validates the static mode before tracing.
            raise ValueError(
                "distribution_pf_mode must be 'forward', 'implicit_bicgstab', "
                "or 'unrolled'."
            )
        (
            flat_voltage,
            voltage_residual,
            current_residual,
            _,
            slack_power,
            line_current,
            _,
            iterations,
        ) = outputs
        bus_voltage = (jnp.abs(flat_voltage[3:]) / self.v_slack).astype(
            jnp.float32
        )
        line_current = jnp.abs(line_current).astype(jnp.float32)
        return DistributionSolve(
            bus_voltage_pu=bus_voltage,
            line_current_A=line_current,
            meter_voltage_pu=bus_voltage[self.agent_net_indices],
            slack_p_kW=jnp.sum(jnp.real(slack_power)).astype(jnp.float32),
            slack_q_kVAr=jnp.sum(jnp.imag(slack_power)).astype(jnp.float32),
            residual=jnp.maximum(
                voltage_residual, current_residual
            ).astype(jnp.float32),
            iterations=jnp.asarray(iterations, dtype=jnp.int32),
        )
