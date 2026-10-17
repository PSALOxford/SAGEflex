"""Three-phase distribution network block."""

from __future__ import annotations

import chex
import jax
from flax import struct
import jax.numpy as jnp
import numpy as np

from sageflex.networks.linear_solvers import require_sparse_linear_solver
from sageflex.networks.api import (
    NetworkNumericBounds,
    NetworkNumericPrecision,
    NetworkStep,
    SolverStatus,
    StatelessNetworkState,
)

from sageflex.networks.Network_3ph_pf_jax import Network_3ph_jax
from sageflex.networks.profiles import (
    DISTRIBUTION_DEMAND_GROUP,
    distribution_profile_requirement_from_indices,
)
from sageflex.envs.types import ProfileValues
from sageflex.networks.precision import require_power_flow_x64


_SUCCESSFUL_COMPONENT_ABS_LIMIT = np.nextafter(
    np.float32(np.sqrt(np.finfo(np.float32).max)),
    np.float32(0.0),
    dtype=np.float32,
)

DISTRIBUTION_DERIVATIVES = (
    "implicit",
    "unrolled",
)
DISTRIBUTION_POWER_FLOWS = (
    "explicit_zbus",
    "implicit_zbus",
)

_DISTRIBUTION_NUMERIC_PRECISION = NetworkNumericPrecision(
    boundary_input_dtype="float32",
    solver_real_dtype="float64",
    solver_complex_dtype="complex128",
    boundary_output_dtype="float32",
    requires_jax_x64=True,
)


def require_distribution_derivative(value: object) -> str:
    """Require one explicit distribution derivative implementation."""
    if type(value) is not str:
        raise TypeError("distribution_derivative must be a string.")
    if value not in DISTRIBUTION_DERIVATIVES:
        expected = ", ".join(repr(name) for name in DISTRIBUTION_DERIVATIVES)
        raise ValueError(
            f"distribution_derivative must be one of {expected}; received {value!r}."
        )
    return value


def require_distribution_power_flow(value: object) -> str:
    """Require one explicit distribution power-flow representation."""
    if type(value) is not str:
        raise TypeError("distribution_power_flow must be a string.")
    if value not in DISTRIBUTION_POWER_FLOWS:
        expected = ", ".join(repr(name) for name in DISTRIBUTION_POWER_FLOWS)
        raise ValueError(
            f"distribution_power_flow must be one of {expected}; received {value!r}."
        )
    return value


def require_distribution_solver_configuration(
    power_flow: object,
    linear_solver: object,
    derivative: object,
) -> tuple[str, str, str]:
    """Validate one supported distribution numerical configuration."""
    power_flow = require_distribution_power_flow(power_flow)
    linear_solver = require_sparse_linear_solver(
        linear_solver,
        "distribution_linear_solver",
    )
    derivative = require_distribution_derivative(derivative)
    if power_flow == "explicit_zbus" and linear_solver == "spineax_cudss":
        raise ValueError(
            "distribution_linear_solver='spineax_cudss' requires "
            "distribution_power_flow='implicit_zbus'; explicit_zbus already "
            "stores and applies the dense inverse directly."
        )
    if power_flow == "implicit_zbus" and derivative == "unrolled":
        raise ValueError(
            "distribution_power_flow='implicit_zbus' requires "
            "distribution_derivative='implicit'; use explicit_zbus for the "
            "fixed unrolled comparison trace."
        )
    return power_flow, linear_solver, derivative


@struct.dataclass
class FeederModel:
    """Three-phase topology, fixed loads and meter connections."""

    network_name: str = struct.field(pytree_node=False, default="ieee13")
    feeder_base_load_scale: float = struct.field(
        pytree_node=False,
        default=0.2,
    )
    # Numeric limits may differ inside an exact-size feeder batch; they are
    # leaves, not part of the shared topology/solver PyTree metadata.
    v_min: float = 0.95
    v_max: float = 1.05
    line_amp_limit: float = 300.0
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


@struct.dataclass
class DistributionMeasurements:
    """Physical feeder outputs without task-specific padded placeholders."""

    bus_voltage_pu: chex.Array  # float32 (N_phase,)
    line_current_A: chex.Array  # float32 (N_line, 3)
    meter_voltage_pu: chex.Array  # float32 (A,)


@struct.dataclass
class DistributionNetwork:
    """Three-phase Z-bus power flow with one derivative choice."""

    feeder: FeederModel
    distribution_derivative: str = struct.field(
        pytree_node=False,
        default="implicit",
    )
    distribution_power_flow: str = struct.field(
        pytree_node=False,
        default="explicit_zbus",
    )
    distribution_linear_solver: str = struct.field(
        pytree_node=False,
        default="native_bicgstab",
    )
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def numeric_precision(self) -> NetworkNumericPrecision:
        """Declare x64 solver internals and the float32 public boundary."""
        return _DISTRIBUTION_NUMERIC_PRECISION

    @classmethod
    def create(
        cls,
        *,
        network_name: str,
        num_meters: int,
        seed: int,
        v_min: float,
        v_max: float,
        i_limit: float,
        episode_length: int,
        feeder_base_load_scale: float,
        meter_to_bus: list[int | None],
        distribution_derivative: str,
        distribution_power_flow: str = "explicit_zbus",
        distribution_linear_solver: str = "native_bicgstab",
    ) -> "DistributionNetwork":
        require_power_flow_x64()
        (
            distribution_power_flow,
            distribution_linear_solver,
            distribution_derivative,
        ) = require_distribution_solver_configuration(
            distribution_power_flow,
            distribution_linear_solver,
            distribution_derivative,
        )
        num_meters = int(num_meters)
        seed = int(seed)
        v_min, v_max = (
            float(np.float32(float(v_min))),
            float(np.float32(float(v_max))),
        )
        i_limit = float(np.float32(float(i_limit)))
        episode_length = int(episode_length)
        feeder_base_load_scale = float(np.float32(float(feeder_base_load_scale)))
        requested_indices = meter_to_bus
        pf_model = Network_3ph_jax(
            network_name=network_name,
            power_flow=distribution_power_flow,
            linear_solver=distribution_linear_solver,
        )
        pf_model.vmin = v_min
        pf_model.vmax = v_max
        s_loads, s_wye, s_del = pf_model.get_zbus_pf_inps_from_bus_df()
        base_sl = jax.device_put(s_loads * feeder_base_load_scale)
        base_sw = jax.device_put(s_wye * feeder_base_load_scale)
        base_sd = jax.device_put(s_del * feeder_base_load_scale)

        connections = pf_model.bus_df["connect"].values
        energised_phases = (np.abs(pf_model.Y.diagonal()) > 1.0e-5).reshape(-1, 3)
        # Wye slots use A/B/C; delta slots use AB/BC/CA and need both ends.
        is_wye_bus = connections[1:] == "Y"
        valid_connections = energised_phases & (
            is_wye_bus[:, None] | np.roll(energised_phases, -1, axis=1)
        )
        valid_indices = np.flatnonzero(valid_connections).tolist()
        if network_name == "ieee123":
            valid_indices = [
                index for index in valid_indices if np.abs(s_loads[index]) > 1.0e-3
            ]
        chosen_indices: list[int | None] = [None] * num_meters
        missing_positions: list[int] = []
        for meter_index, requested_index in enumerate(requested_indices):
            if requested_index is None:
                missing_positions.append(meter_index)
                continue
            chosen_indices[meter_index] = int(requested_index)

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
        connection_by_phase = {
            (bus_index - 1) * 3 + phase: connections[bus_index]
            for bus_index in range(1, len(pf_model.bus_df))
            for phase in range(3)
        }
        is_wye_np = np.asarray([connection_by_phase[index] == "Y" for index in chosen])
        is_del_np = np.logical_not(is_wye_np)
        is_wye = jax.device_put(jnp.asarray(is_wye_np, dtype=jnp.float32))
        is_del = jax.device_put(jnp.asarray(is_del_np, dtype=jnp.float32))

        phase_number = chosen % 3 + 1
        connection_type = phase_number + 3 * is_del_np
        agent_connection_type = jax.device_put(
            jnp.asarray(connection_type / 6.0, dtype=jnp.float32)
        )

        # The legacy linear model is set up once to expose voltage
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
        pf_model.release_dense_impedance()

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
        feeder = FeederModel(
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
        return cls(
            feeder=feeder,
            distribution_derivative=distribution_derivative,
            distribution_power_flow=distribution_power_flow,
            distribution_linear_solver=distribution_linear_solver,
            profile_requirements=(
                distribution_profile_requirement_from_indices(
                    tuple(
                        int(index) for index in np.asarray(feeder.fixed_demand_indices)
                    )
                ),
            ),
        )

    @staticmethod
    def initial_state() -> StatelessNetworkState:
        return StatelessNetworkState()

    @property
    def meter_to_bus(self) -> chex.Array:
        return self.feeder.agent_net_indices

    @property
    def injection_component_abs_limit(self) -> np.float32:
        """Keep the internal kW-to-VA multiplication finite in complex64."""
        approximate = np.float32(np.finfo(np.float32).max / 1000.0)
        return np.nextafter(
            approximate,
            np.float32(0.0),
            dtype=np.float32,
        )

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        """Bound finite successful slack outputs by the float32 domain."""
        del aggregate_p_abs_kW, aggregate_q_abs_kVAr
        maximum = np.float32(np.finfo(np.float32).max)
        return NetworkNumericBounds(
            substation_p_abs_kW=maximum,
            substation_q_abs_kVAr=maximum,
            voltage_abs_pu=_SUCCESSFUL_COMPONENT_ABS_LIMIT,
            line_current_abs_A=_SUCCESSFUL_COMPONENT_ABS_LIMIT,
            line_flow_abs_MVA=np.float32(0.0),
        )

    def step(
        self,
        state: StatelessNetworkState,
        p_kW: chex.Array,
        q_kVAr: chex.Array,
        profile_values: ProfileValues | None = None,
    ) -> NetworkStep:
        """Solve import-positive float32 meter injections with shape ``(A,)``."""

        loads_va = (p_kW + 1j * q_kVAr).astype(jnp.complex64) * 1000.0
        expected_shape = (int(self.feeder.fixed_demand_indices.shape[0]),)
        fixed_demand_scale = (
            jnp.ones(expected_shape, dtype=jnp.float32)
            if profile_values is None
            else profile_values[DISTRIBUTION_DEMAND_GROUP]["demand"]
        )
        base_multiplier = (
            jnp.ones(self.feeder.base_sl.shape, dtype=jnp.float32)
            .at[self.feeder.fixed_demand_indices]
            .set(fixed_demand_scale)
        )
        wye_load = (
            (self.feeder.base_sw * base_multiplier)
            .at[self.feeder.agent_net_indices]
            .add(loads_va * self.feeder.agent_is_wye)
        )
        delta_load = (
            (self.feeder.base_sd * base_multiplier)
            .at[self.feeder.agent_net_indices]
            .add(loads_va * self.feeder.agent_is_del)
        )
        outputs = self.feeder.pf_model.zbus_pf_jax_imp(
            S_PQ_wye=wye_load,
            S_PQ_del=delta_load,
            method=self.distribution_derivative,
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
        bus_voltage = (jnp.abs(flat_voltage[3:]) / self.feeder.v_slack).astype(
            jnp.float32
        )
        line_current = jnp.abs(line_current).astype(jnp.float32)
        meter_voltage = bus_voltage[self.feeder.agent_net_indices]
        slack_p_kW = jnp.sum(jnp.real(slack_power)).astype(jnp.float32)
        slack_q_kVAr = jnp.sum(jnp.imag(slack_power)).astype(jnp.float32)
        residual = jnp.maximum(voltage_residual, current_residual).astype(jnp.float32)
        measurements = DistributionMeasurements(
            bus_voltage_pu=bus_voltage,
            line_current_A=line_current,
            meter_voltage_pu=meter_voltage,
        )
        finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(p_kW)),
                    jnp.all(jnp.isfinite(q_kVAr)),
                    jnp.all(jnp.isfinite(measurements.bus_voltage_pu)),
                    jnp.all(jnp.isfinite(measurements.line_current_A)),
                    jnp.all(jnp.isfinite(measurements.meter_voltage_pu)),
                    jnp.all(
                        jnp.abs(measurements.bus_voltage_pu)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.all(
                        jnp.abs(measurements.line_current_A)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.all(
                        jnp.abs(measurements.meter_voltage_pu)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.isfinite(slack_p_kW),
                    jnp.isfinite(slack_q_kVAr),
                    jnp.isfinite(residual),
                )
            )
        )
        tolerance = jnp.asarray(
            max(self.feeder.pf_model.tol_v, self.feeder.pf_model.tol_i),
            dtype=jnp.float32,
        )
        return NetworkStep(
            state=state,
            substation_p_kW=slack_p_kW,
            substation_q_kVAr=slack_q_kVAr,
            status=SolverStatus(
                converged=jnp.logical_and(finite, residual <= tolerance),
                residual=residual,
                iterations=jnp.asarray(iterations, dtype=jnp.int32),
            ),
            measurements=measurements,
        )
