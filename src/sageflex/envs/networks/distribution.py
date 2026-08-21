"""Three-phase distribution network block."""

from __future__ import annotations

import chex
from flax import struct
import jax.numpy as jnp
import numpy as np

from ...numerics.linear_solvers import require_sparse_linear_solver
from .api import (
    NetworkNumericBounds,
    NetworkNumericPrecision,
    NetworkStep,
    SolverStatus,
    StatelessNetworkState,
)
from ..tools.network_validation import (
    require_non_negative_float,
    require_non_negative_integer,
    require_positive_float,
    require_positive_integer,
    require_voltage_bounds,
    validate_meter_injections,
)
from .distribution_core import DistributionNetworkCore
from .profiles import (
    DISTRIBUTION_DEMAND_GROUP,
    distribution_profile_requirement_from_indices,
)
from ..types import ProfileValues
from ...networks.precision import require_power_flow_x64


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
        expected = ", ".join(
            repr(name) for name in DISTRIBUTION_DERIVATIVES
        )
        raise ValueError(
            f"distribution_derivative must be one of {expected}; received "
            f"{value!r}."
        )
    return value


def require_distribution_power_flow(value: object) -> str:
    """Require one explicit distribution power-flow representation."""
    if type(value) is not str:
        raise TypeError("distribution_power_flow must be a string.")
    if value not in DISTRIBUTION_POWER_FLOWS:
        expected = ", ".join(repr(name) for name in DISTRIBUTION_POWER_FLOWS)
        raise ValueError(
            "distribution_power_flow must be one of "
            f"{expected}; received {value!r}."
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
class DistributionMeasurements:
    """Physical feeder outputs without task-specific padded placeholders."""

    bus_voltage_pu: chex.Array  # float32 (N_phase,)
    line_current_A: chex.Array  # float32 (N_line, 3)
    meter_voltage_pu: chex.Array  # float32 (A,)


@struct.dataclass
class DistributionNetwork:
    """Three-phase Z-bus power flow with one derivative choice."""

    feeder: DistributionNetworkCore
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
        num_meters = require_positive_integer(num_meters, "num_meters")
        seed = require_non_negative_integer(seed, "seed")
        v_min, v_max = require_voltage_bounds(
            v_min,
            v_max,
            "distribution voltage bounds",
        )
        i_limit = require_positive_float(i_limit, "i_limit")
        episode_length = require_positive_integer(
            episode_length,
            "episode_length",
        )
        feeder_base_load_scale = require_non_negative_float(
            feeder_base_load_scale,
            "feeder_base_load_scale",
        )
        feeder = DistributionNetworkCore.create(
            network_name=network_name,
            num_devices=num_meters,
            seed=seed,
            v_min=v_min,
            v_max=v_max,
            i_limit=i_limit,
            episode_length=episode_length,
            feeder_base_load_scale=feeder_base_load_scale,
            agent_net_indices=meter_to_bus,
            distribution_power_flow=distribution_power_flow,
            distribution_linear_solver=distribution_linear_solver,
        )
        return cls(
            feeder=feeder,
            distribution_derivative=distribution_derivative,
            distribution_power_flow=distribution_power_flow,
            distribution_linear_solver=distribution_linear_solver,
            profile_requirements=(
                distribution_profile_requirement_from_indices(
                    tuple(
                        int(index)
                        for index in np.asarray(feeder.fixed_demand_indices)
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
        p_kW, q_kVAr = validate_meter_injections(
            p_kW,
            q_kVAr,
            int(self.feeder.agent_net_indices.shape[0]),
        )
        loads_va = (p_kW + 1j * q_kVAr).astype(jnp.complex64) * 1000.0
        expected_shape = (int(self.feeder.fixed_demand_indices.shape[0]),)
        fixed_demand_scale = (
            jnp.ones(expected_shape, dtype=jnp.float32)
            if profile_values is None
            else profile_values[DISTRIBUTION_DEMAND_GROUP]["demand"]
        )
        if (
            getattr(fixed_demand_scale, "dtype", None) != jnp.float32
            or getattr(fixed_demand_scale, "shape", None) != expected_shape
        ):
            raise ValueError(
                f"{DISTRIBUTION_DEMAND_GROUP}.demand must be float32 with "
                f"shape {expected_shape}."
            )
        feeder_step = self.feeder.step(
            loads_va,
            fixed_demand_scale,
            distribution_derivative=self.distribution_derivative,
        )
        measurements = DistributionMeasurements(
            bus_voltage_pu=feeder_step.bus_voltage_pu,
            line_current_A=feeder_step.line_current_A,
            meter_voltage_pu=feeder_step.meter_voltage_pu,
        )
        residual = feeder_step.residual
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
                    jnp.isfinite(feeder_step.slack_p_kW),
                    jnp.isfinite(feeder_step.slack_q_kVAr),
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
            substation_p_kW=feeder_step.slack_p_kW,
            substation_q_kVAr=feeder_step.slack_q_kVAr,
            status=SolverStatus(
                converged=jnp.logical_and(finite, residual <= tolerance),
                residual=residual,
                iterations=feeder_step.iterations,
            ),
            measurements=measurements,
        )
