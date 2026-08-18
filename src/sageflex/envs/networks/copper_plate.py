"""Copper-plate network for aggregate HEMS experiments."""

from __future__ import annotations

import chex
from flax import struct
import jax.numpy as jnp
import numpy as np

from .api import (
    NetworkNumericBounds,
    NetworkNumericPrecision,
    NetworkStep,
    SolverStatus,
    StatelessNetworkState,
)
from ..types import ProfileValues
from ..tools.network_validation import (
    require_non_negative_float,
    require_positive_integer,
    validate_meter_injections,
)


_COPPER_PLATE_NUMERIC_PRECISION = NetworkNumericPrecision(
    boundary_input_dtype="float32",
    solver_real_dtype="float32",
    solver_complex_dtype=None,
    boundary_output_dtype="float32",
    requires_jax_x64=False,
)


@struct.dataclass
class CopperPlateMeasurements:
    """Empty measurement PyTree: a copper plate has no bus or line state."""


@struct.dataclass
class CopperPlateNetwork:
    """Lossless aggregate network with import/export capacity parameters."""

    num_meters: int = struct.field(pytree_node=False)
    substation_import_limit_kW: float = struct.field(pytree_node=False)
    substation_export_limit_kW: float = struct.field(pytree_node=False)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def numeric_precision(self) -> NetworkNumericPrecision:
        """Declare float32 arithmetic without adding a dynamic PyTree field."""
        return _COPPER_PLATE_NUMERIC_PRECISION

    @classmethod
    def create(
        cls,
        *,
        num_meters: int,
        substation_import_limit_kW: float,
        substation_export_limit_kW: float,
    ) -> "CopperPlateNetwork":
        """Validate static capacity parameters outside JAX tracing."""
        return cls(
            num_meters=require_positive_integer(
                num_meters,
                "Copper-plate num_meters",
            ),
            substation_import_limit_kW=require_non_negative_float(
                substation_import_limit_kW,
                "Copper-plate substation_import_limit_kW",
            ),
            substation_export_limit_kW=require_non_negative_float(
                substation_export_limit_kW,
                "Copper-plate substation_export_limit_kW",
            ),
        )

    @property
    def meter_to_bus(self) -> chex.Array:
        """Use one explicit copper-plate location per logical meter."""
        return jnp.arange(self.num_meters, dtype=jnp.int32)

    @property
    def injection_component_abs_limit(self) -> np.float32:
        """Copper-plate arithmetic accepts the full finite float32 range."""
        return np.float32(np.finfo(np.float32).max)

    @staticmethod
    def initial_state() -> StatelessNetworkState:
        return StatelessNetworkState()

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        """A lossless copper plate preserves aggregate P/Q magnitudes."""
        return NetworkNumericBounds(
            substation_p_abs_kW=np.float32(aggregate_p_abs_kW),
            substation_q_abs_kVAr=np.float32(aggregate_q_abs_kVAr),
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )

    def step(
        self,
        state: StatelessNetworkState,
        p_kW: chex.Array,
        q_kVAr: chex.Array,
        profile_values: ProfileValues | None = None,
    ) -> NetworkStep:
        """Aggregate float32 ``(A,)`` meter injections without padding."""
        del profile_values
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, self.num_meters
        )
        substation_p_kW = jnp.sum(p_kW, dtype=jnp.float32)
        substation_q_kVAr = jnp.sum(q_kVAr, dtype=jnp.float32)
        finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(p_kW)),
                    jnp.all(jnp.isfinite(q_kVAr)),
                    jnp.isfinite(substation_p_kW),
                    jnp.isfinite(substation_q_kVAr),
                )
            )
        )
        residual = jnp.where(finite, 0.0, jnp.inf).astype(jnp.float32)
        return NetworkStep(
            state=state,
            substation_p_kW=substation_p_kW,
            substation_q_kVAr=substation_q_kVAr,
            status=SolverStatus(
                converged=jnp.asarray(finite, dtype=jnp.bool_),
                residual=residual,
                iterations=jnp.asarray(0, dtype=jnp.int32),
            ),
            measurements=CopperPlateMeasurements(),
        )
