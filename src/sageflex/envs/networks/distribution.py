"""Adapter exposing the existing three-phase solver as a typed backend."""

from __future__ import annotations

import chex
from flax import struct
import jax.numpy as jnp
import numpy as np

from .api import (
    NetworkNumericBounds,
    NetworkStep,
    SolverStatus,
    StatelessNetworkState,
    require_non_negative_integer,
    require_positive_float,
    require_positive_integer,
    require_voltage_bounds,
    validate_meter_injections,
)
from .distribution_core import DistributionNetworkCore


_SUCCESSFUL_COMPONENT_ABS_LIMIT = np.nextafter(
    np.float32(np.sqrt(np.finfo(np.float32).max)),
    np.float32(0.0),
    dtype=np.float32,
)


@struct.dataclass
class DistributionMeasurements:
    """Physical feeder outputs without task-specific padded placeholders."""

    bus_voltage_pu: chex.Array  # float32 (N_phase,)
    line_current_A: chex.Array  # float32 (N_line, 3)
    meter_voltage_pu: chex.Array  # float32 (A,)


@struct.dataclass
class DistributionBackend:
    """Three-phase distribution power flow with a static meter-to-bus map."""

    network: DistributionNetworkCore
    pf_method: str | None = struct.field(pytree_node=False, default=None)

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
        meter_to_bus: list[int | None],
        pf_method: str | None,
    ) -> "DistributionBackend":
        supported_methods = {None, "no_grad", "gmres_solver", "direct_unfold"}
        if pf_method is not None and type(pf_method) is not str:
            raise ValueError(
                "pf_method must be one of None, 'no_grad', 'gmres_solver', "
                "or 'direct_unfold'."
            )
        if pf_method not in supported_methods:
            raise ValueError(
                "pf_method must be one of None, 'no_grad', 'gmres_solver', "
                "or 'direct_unfold'."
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
        network = DistributionNetworkCore.create(
            network_name=network_name,
            num_devices=num_meters,
            seed=seed,
            v_min=v_min,
            v_max=v_max,
            i_limit=i_limit,
            episode_length=episode_length,
            agent_net_indices=meter_to_bus,
        )
        return cls(network=network, pf_method=pf_method)

    @staticmethod
    def initial_state() -> StatelessNetworkState:
        return StatelessNetworkState()

    @property
    def meter_to_bus(self) -> chex.Array:
        return self.network.agent_net_indices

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
    ) -> NetworkStep:
        """Solve import-positive float32 meter injections with shape ``(A,)``."""
        p_kW, q_kVAr = validate_meter_injections(
            p_kW,
            q_kVAr,
            int(self.network.agent_net_indices.shape[0]),
        )
        loads_va = (p_kW + 1j * q_kVAr).astype(jnp.complex64) * 1000.0
        result = self.network.step(loads_va, pf_method=self.pf_method)
        measurements = DistributionMeasurements(
            bus_voltage_pu=result.bus_voltage_pu,
            line_current_A=result.line_current_A,
            meter_voltage_pu=result.meter_voltage_pu,
        )
        residual = result.residual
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
                    jnp.isfinite(result.slack_p_kW),
                    jnp.isfinite(result.slack_q_kVAr),
                    jnp.isfinite(residual),
                )
            )
        )
        tolerance = jnp.asarray(
            max(self.network.pf_model.tol_v, self.network.pf_model.tol_i),
            dtype=jnp.float32,
        )
        return NetworkStep(
            state=state,
            substation_p_kW=result.slack_p_kW,
            substation_q_kVAr=result.slack_q_kVAr,
            status=SolverStatus(
                converged=jnp.logical_and(finite, residual <= tolerance),
                residual=residual,
                iterations=result.iterations,
            ),
            measurements=measurements,
        )
