"""Hierarchical transmission + distribution environment.

The distribution feeder is treated as a PV bus in the transmission network:
only the feeder slack real power is injected into the transmission PF, while
transmission-side Q at the connection bus is solved by the NR system.

This environment is a **sibling** of
:class:`~sageflex.envs.distnet_env.DistNetEnv`, not a subclass. It reuses the
feeder equations by calling
:mod:`sageflex.envs.feeder` with its own nested feeder backend,
which is why no inheritance is needed to share them.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
import numpy as np

from ..data.providers import BaseEpisodeProvider
from .differentiability import TRANSDISTNET_V0_DIFFERENTIABILITY
from .feeder import (
    interpret_feeder_step,
    resolve_capacity_scaler,
    voltage_constraint_scale,
)
from .grid_env import GridEnv, State
from .logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
    TelemetryField,
)
from .networks.api import (
    NetworkBackend,
    NetworkStep,
    SolverStatus,
    require_normal_float32,
    require_positive_float,
    require_positive_integer,
    require_voltage_bounds,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


__all__ = ("TransDistNetEnv", "EnvParams", "State")


@struct.dataclass
class EnvParams:
    """Hierarchical network knobs."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = None
    solver_failure_penalty: float = 1.0
    transmission_v_min: float = 0.94
    transmission_v_max: float = 1.06
    transmission_line_mva_limit: float | None = None


class TransDistNetEnv(GridEnv):
    """Distribution-first environment with an AC transmission solve.

    ``GridEnv`` exposes the shared state, actions, observation, costs,
    constraints, rewards, and transition. This class defines coupled physics.
    """

    def _resolve_env_params(
        self,
        env_params: EnvParams,
        network_name: str,
    ) -> EnvParams:
        """Resolve feeder scaling before the typed device batches are built."""
        env_params = self._validate_grid_params(env_params)
        return resolve_capacity_scaler(
            env_params,
            network_name,
            self.num_controllable_devices,
        )

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        transmission_case: str = "case14",
        transmission_connection_bus: int = 10,
        transmission_num_iterations: int = 10,
        transmission_power_scale: float | None = None,
        transmission_tolerance: float = 1e-5,
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
        network_backend: NetworkBackend | None = None,
    ):
        """Validate the transmission knobs and build the coupled backend."""
        transmission_connection_bus = require_positive_integer(
            transmission_connection_bus,
            "transmission_connection_bus",
        )
        transmission_num_iterations = require_positive_integer(
            transmission_num_iterations,
            "transmission_num_iterations",
        )
        transmission_tolerance = require_positive_float(
            transmission_tolerance,
            "transmission_tolerance",
        )
        if transmission_power_scale is not None:
            transmission_power_scale = require_positive_float(
                transmission_power_scale,
                "transmission_power_scale",
            )
        transmission_v_min, transmission_v_max = require_voltage_bounds(
            env_params.transmission_v_min,
            env_params.transmission_v_max,
            "transmission voltage bounds",
        )
        transmission_line_mva_limit = env_params.transmission_line_mva_limit
        if transmission_line_mva_limit is not None:
            transmission_line_mva_limit = require_positive_float(
                transmission_line_mva_limit,
                "transmission_line_mva_limit",
            )
        env_params = env_params.replace(
            transmission_v_min=transmission_v_min,
            transmission_v_max=transmission_v_max,
            transmission_line_mva_limit=transmission_line_mva_limit,
        )
        self.transmission_case = transmission_case
        self.transmission_connection_bus = transmission_connection_bus
        self.transmission_num_iterations = transmission_num_iterations
        self.transmission_power_scale = transmission_power_scale
        self.transmission_tolerance = transmission_tolerance
        super().__init__(
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            mode=mode,
            network_seed=network_seed,
            network_name=network_name,
            env_params=env_params,
            action_type=action_type,
            action_nbins=action_nbins,
            episode_provider=episode_provider,
            env_logic=env_logic,
            network_backend=network_backend,
        )
        backend = self.network_backend
        from .networks.transmission_distribution import (
            TransmissionDistributionBackend,
        )

        if isinstance(backend, TransmissionDistributionBackend):
            # Store the values validated by the selected backend factory.
            self.transmission_connection_bus = backend.transmission.connection_bus
            self.transmission_num_iterations = backend.transmission_iterations
            self.transmission_tolerance = backend.transmission_tolerance
        self.differentiability_signature = TRANSDISTNET_V0_DIFFERENTIABILITY

    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: EnvParams,
        network_backend: NetworkBackend | None,
    ) -> None:
        """Build the coupled grid and its four global constraints."""
        from .networks.transmission_distribution import (
            TransmissionDistributionBackend,
        )

        self.global_constraint_names = [
            "distribution_voltage",
            "transmission_voltage",
            "transmission_lineflow",
            "network_failure",
        ]
        self.global_constraint_original_names = {
            "distribution_voltage": "distribution_voltage_pu",
            "transmission_voltage": "transmission_voltage_pu",
            "transmission_lineflow": "transmission_lineflow_mva",
            "network_failure": "network_failure_flag",
        }
        if network_backend is None:
            network_backend = TransmissionDistributionBackend.create(
                distribution_kwargs={
                    "network_name": network_name,
                    "num_meters": self.num_agents,
                    "seed": network_seed,
                    "v_min": env_params.v_min,
                    "v_max": env_params.v_max,
                    "i_limit": env_params.line_amp_limit,
                    "episode_length": int(round(hours / dt)),
                    "meter_to_bus": self._meter_bus_assignments(),
                    "pf_method": self.pf_method,
                },
                transmission_case=self.transmission_case,
                transmission_connection_bus=self.transmission_connection_bus,
                transmission_iterations=self.transmission_num_iterations,
                transmission_power_scale=self.transmission_power_scale,
                transmission_v_min=env_params.transmission_v_min,
                transmission_v_max=env_params.transmission_v_max,
                transmission_line_mva_limit=(
                    env_params.transmission_line_mva_limit
                ),
                transmission_tolerance=self.transmission_tolerance,
            )
        if not isinstance(network_backend, TransmissionDistributionBackend):
            raise TypeError(
                "TransDistNetEnv requires a "
                "TransmissionDistributionBackend."
            )
        self.set_network_backend(network_backend)
        self.distribution_voltage_normalisation = voltage_constraint_scale(
            self, network_backend.distribution
        )
        transmission = network_backend.transmission
        voltage_normalisation = require_normal_float32(
            (transmission.v_max - transmission.v_min)
            / 2.0
            * self.episode_length,
            "transmission voltage constraint normalisation",
        )
        self.transmission_voltage_normalisation = jnp.asarray(
            voltage_normalisation,
            dtype=jnp.float32,
        )
        line_scale = max(
            transmission.line_mva_limit * self.episode_length,
            1.0e-6,
        )
        line_normalisation = require_normal_float32(
            line_scale,
            "transmission line constraint normalisation",
        )
        self.transmission_line_normalisation = jnp.asarray(
            line_normalisation,
            dtype=jnp.float32,
        )
        try:
            one_sided_voltage_margin_bound = _float32_reduction_bound(
                np.asarray(
                    [
                        self.network_numeric_bounds.voltage_abs_pu,
                        max(
                            abs(transmission.v_min),
                            abs(transmission.v_max),
                        ),
                    ],
                    dtype=np.float32,
                ),
                "Maximum one-sided transmission voltage margin",
            )
            voltage_margin_bound = _float32_reduction_bound(
                np.asarray(
                    [
                        one_sided_voltage_margin_bound,
                        one_sided_voltage_margin_bound,
                    ],
                    dtype=np.float32,
                ),
                "Maximum two-sided transmission voltage violation",
            )
            line_margin_bound = _float32_reduction_bound(
                np.asarray(
                    [
                        self.network_numeric_bounds.line_flow_abs_MVA,
                        transmission.line_mva_limit,
                    ],
                    dtype=np.float32,
                ),
                "Maximum transmission line-flow margin",
            )
            _float32_division_upper_bound(
                float(voltage_margin_bound),
                float(voltage_normalisation),
                "Maximum normalised transmission voltage margin",
            )
            if transmission.line_mva_limit > 0.0:
                _float32_division_upper_bound(
                    float(line_margin_bound),
                    float(line_normalisation),
                    "Maximum normalised transmission line-flow margin",
                )
        except ValueError as exc:
            raise ValueError(
                "Transmission constraints must remain finite in float32 over "
                "the backend output domain."
            ) from exc

    def interpret_network_step(
        self,
        backend_step: NetworkStep,
    ) -> NetworkOutput:
        """Interpret coupled measurements without exposing solver internals."""
        from .networks.transmission_distribution import (
            TransmissionDistributionMeasurements,
            TransmissionMeasurements,
        )

        measurements = backend_step.measurements
        if not isinstance(measurements, TransmissionDistributionMeasurements):
            raise TypeError(
                "TransDistNet default logic requires "
                "TransmissionDistributionMeasurements."
            )
        if not isinstance(measurements.distribution_status, SolverStatus):
            raise TypeError(
                "TransmissionDistributionMeasurements.distribution_status "
                "must be SolverStatus."
            )
        if not isinstance(measurements.transmission_status, SolverStatus):
            raise TypeError(
                "TransmissionDistributionMeasurements.transmission_status "
                "must be SolverStatus."
            )
        distribution_step = backend_step.replace(
            measurements=measurements.distribution,
            status=measurements.distribution_status,
        )
        # Reuse the feeder equations by passing the nested backend explicitly;
        # no inheritance from DistNetEnv is involved.
        distribution_output = interpret_feeder_step(
            self,
            distribution_step,
            self.network_backend.distribution,
            self.distribution_voltage_normalisation,
        )
        transmission = self.network_backend.transmission
        transmission_measurements = measurements.transmission
        if not isinstance(transmission_measurements, TransmissionMeasurements):
            raise TypeError(
                "TransmissionDistributionMeasurements.transmission must be "
                "TransmissionMeasurements."
            )
        num_buses = int(transmission.p_inj_base.shape[0])
        num_lines = int(transmission.branch_from.shape[0])
        self._require_float32_shape(
            transmission_measurements.bus_voltage_pu,
            "transmission bus_voltage_pu",
            (num_buses,),
        )
        self._require_float32_shape(
            transmission_measurements.bus_angle_rad,
            "transmission bus_angle_rad",
            (num_buses,),
        )
        self._require_float32_shape(
            transmission_measurements.line_flow_MVA,
            "transmission line_flow_MVA",
            (num_lines,),
        )
        transmission_domain_valid = jnp.logical_and(
            jnp.all(
                jnp.abs(transmission_measurements.bus_voltage_pu)
                <= self.network_numeric_bounds.voltage_abs_pu
            ),
            jnp.all(
                jnp.abs(transmission_measurements.line_flow_MVA)
                <= self.network_numeric_bounds.line_flow_abs_MVA
            ),
        )
        distribution_status = distribution_output.backend_step.status
        transmission_status = measurements.transmission_status.replace(
            converged=jnp.logical_and(
                measurements.transmission_status.converged,
                transmission_domain_valid,
            )
        )
        overall_converged = jnp.all(
            jnp.stack(
                (
                    backend_step.status.converged,
                    distribution_status.converged,
                    transmission_status.converged,
                )
            )
        )
        measurements = measurements.replace(
            distribution_status=distribution_status,
            transmission_status=transmission_status,
        )
        backend_step = backend_step.replace(
            status=backend_step.status.replace(converged=overall_converged),
            measurements=measurements,
        )
        failure_violation, failure_margin = self._solver_failure_constraint(
            overall_converged
        )
        constraint_voltage = transmission_measurements.bus_voltage_pu[
            transmission.voltage_constraint_idx
        ]
        lower_margin = jnp.max(transmission.v_min - constraint_voltage)
        upper_margin = jnp.max(constraint_voltage - transmission.v_max)
        voltage_violation, voltage_margin = self._two_sided_constraint(
            lower_margin, upper_margin
        )
        voltage_den = self.transmission_voltage_normalisation
        max_line_mva = jnp.max(transmission_measurements.line_flow_MVA)
        line_margin = (max_line_mva - transmission.line_mva_limit).astype(
            jnp.float32
        )
        line_enabled = transmission.line_mva_limit > 0.0
        line_violation = jnp.where(
            line_enabled, jax.nn.relu(line_margin), 0.0
        ).astype(jnp.float32)
        line_margin = jnp.where(line_enabled, line_margin, 0.0).astype(jnp.float32)
        line_den = self.transmission_line_normalisation
        return NetworkOutput(
            backend_step=backend_step,
            state_update=distribution_output.state_update,
            voltage_observation=distribution_output.voltage_observation,
            normalised_constraints={
                "distribution_voltage": distribution_output.normalised_constraints[
                    "voltage"
                ],
                "transmission_voltage": (voltage_violation / voltage_den).astype(
                    jnp.float32
                ),
                "transmission_lineflow": (line_violation / line_den).astype(
                    jnp.float32
                ),
                "network_failure": failure_violation,
            },
            raw_constraints={
                "distribution_voltage_pu": distribution_output.raw_constraints[
                    "voltage_pu"
                ],
                "transmission_voltage_pu": voltage_violation.astype(jnp.float32),
                "transmission_lineflow_mva": line_violation,
                "network_failure_flag": failure_violation,
            },
            normalised_constraint_margins={
                "distribution_voltage": (
                    distribution_output.normalised_constraint_margins["voltage"]
                ),
                "transmission_voltage": (voltage_margin / voltage_den).astype(
                    jnp.float32
                ),
                "transmission_lineflow": (line_margin / line_den).astype(
                    jnp.float32
                ),
                "network_failure": failure_margin,
            },
            raw_constraint_margins={
                "distribution_voltage_pu": (
                    distribution_output.raw_constraint_margins["voltage_pu"]
                ),
                "transmission_voltage_pu": voltage_margin,
                "transmission_lineflow_mva": line_margin,
                "network_failure_flag": failure_margin,
            },
            constraint_applicability={
                "distribution_voltage": measurements.distribution_status.converged,
                "transmission_voltage": measurements.transmission_status.converged,
                "transmission_lineflow": jnp.asarray(
                    jnp.logical_and(
                        line_enabled,
                        measurements.transmission_status.converged,
                    ),
                    dtype=jnp.bool_,
                ),
                "network_failure": jnp.asarray(True, dtype=jnp.bool_),
            },
            telemetry={
                "distribution_slack_p_kW": backend_step.substation_p_kW,
                "distribution_solver_converged": (
                    measurements.distribution_status.converged
                ),
                "distribution_solver_residual": (
                    measurements.distribution_status.residual
                ),
                "distribution_solver_iterations": (
                    measurements.distribution_status.iterations
                ),
                "transmission_solver_converged": (
                    measurements.transmission_status.converged
                ),
                "transmission_solver_residual": (
                    measurements.transmission_status.residual
                ),
                "transmission_solver_iterations": (
                    measurements.transmission_status.iterations
                ),
                "transmission_lineflow_actual_MVA": max_line_mva,
                "transmission_constraint_voltage_min_pu": jnp.asarray(
                    jnp.min(constraint_voltage), dtype=jnp.float32
                ),
                "transmission_constraint_voltage_max_pu": jnp.asarray(
                    jnp.max(constraint_voltage), dtype=jnp.float32
                ),
            },
        )

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Declare transmission diagnostics kept out of training TimeSteps."""
        return (
            TelemetryField("distribution_slack_p_kW", (), "kW"),
            TelemetryField("distribution_solver_converged", (), "bool", "bool"),
            TelemetryField("distribution_solver_residual", (), "solver residual"),
            TelemetryField(
                "distribution_solver_iterations", (), "count", "int32"
            ),
            TelemetryField("transmission_solver_converged", (), "bool", "bool"),
            TelemetryField("transmission_solver_residual", (), "solver residual"),
            TelemetryField(
                "transmission_solver_iterations", (), "count", "int32"
            ),
            TelemetryField("transmission_lineflow_actual_MVA", (), "MVA"),
            TelemetryField("transmission_constraint_voltage_min_pu", (), "pu"),
            TelemetryField("transmission_constraint_voltage_max_pu", (), "pu"),
        )
