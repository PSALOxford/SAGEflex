"""Benchmark-local direct transmission environment using current SAGEflex hooks."""

from dataclasses import dataclass

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs.grid_env import GridEnv
from sageflex.networks.api import NetworkNumericBounds, NetworkNumericPrecision
from sageflex.networks.transmission import TransmissionNetwork

from benchmarks.case_study_1.transnet_common import connection_bus_rows, load_case


@struct.dataclass
class EnvironmentParameters:
    case_path: str = struct.field(pytree_node=False)
    linear_solver: str = struct.field(pytree_node=False, default="spineax_cudss")
    max_iterations: int = struct.field(pytree_node=False, default=100)
    tolerance: float = struct.field(pytree_node=False, default=1e-5)
    capacity_scale: float = 1.0
    v_min: float = 0.94
    v_max: float = 1.06
    line_amp_limit: float = 300.0
    line_mva_limit: float = 2500.0
    solver_failure_penalty: float = 0.0


@dataclass(frozen=True)
class DirectTransmissionNetwork:
    """Convert import-positive meter kW to the standalone solver's bus pu."""

    transmission: TransmissionNetwork
    meter_to_bus: jax.Array
    max_iterations: int
    tolerance: float
    profile_requirements: tuple = ()

    @property
    def injection_component_abs_limit(self):
        return np.float32(np.sqrt(np.finfo(np.float32).max) / 16)

    @property
    def numeric_precision(self):
        return NetworkNumericPrecision("float32", "float64", "complex128", "float32", True)

    def numeric_bounds(self, aggregate_p_abs_kW, aggregate_q_abs_kVAr):
        finite_measurement_limit = np.float32(np.sqrt(np.finfo(np.float32).max) / 16)
        return NetworkNumericBounds(
            np.float32(aggregate_p_abs_kW), np.float32(aggregate_q_abs_kVAr),
            finite_measurement_limit, finite_measurement_limit, finite_measurement_limit,
        )

    def initial_solver_state(self):
        return self.transmission.initial_solver_state()

    def solve_pf(self, p_kW, q_kVAr, *, solver_state=None, adjoint_diagnostic=None):
        p_inj, q_inj = self.transmission.specified_power()
        base_kVA = self.transmission.base_mva * 1000.0
        p_inj = p_inj.at[self.meter_to_bus].add(-p_kW.astype(jnp.float64) / base_kVA)
        q_inj = q_inj.at[self.meter_to_bus].add(-q_kVAr.astype(jnp.float64) / base_kVA)
        power_flow = self.transmission.solve_pf(
            p_inj, q_inj, solver_state=solver_state,
            max_iterations=self.max_iterations, convergence_tolerance=self.tolerance,
            adjoint_diagnostic=adjoint_diagnostic,
        )
        return power_flow.replace(substation_p_kW=jnp.sum(p_kW),
                                  substation_q_kVAr=jnp.sum(q_kVAr))


class TransNetEnv(GridEnv):
    """Connect battery agents directly to the common balanced AC case."""

    @classmethod
    def network_profile_requirements(cls, config):
        return ()

    def build_network(self, *, network_name, network_seed, hours, dt,
                      environment_parameters, network):
        parameters = environment_parameters
        self.global_constraint_names = ["transmission_voltage", "transmission_lineflow"]
        self.global_constraint_raw_names = {
            "transmission_voltage": "transmission_voltage_pu",
            "transmission_lineflow": "transmission_lineflow_mva",
        }
        if network is None:
            case = load_case(parameters.case_path)
            transmission = TransmissionNetwork.from_ppc(
                case, case_name=network_name,
                transmission_linear_solver=parameters.linear_solver,
                v_min=parameters.v_min, v_max=parameters.v_max,
                line_mva_limit=parameters.line_mva_limit,
            )
            case_rows = connection_bus_rows(case["bus"], self.num_agents)
            solver_rows = {
                int(bus): row for row, bus in enumerate(np.asarray(transmission.bus_ids))
            }
            mapping = [solver_rows[int(bus)] for bus in case["bus"][case_rows, 0]]
            network = DirectTransmissionNetwork(
                transmission, jnp.asarray(mapping, dtype=jnp.int32),
                parameters.max_iterations, parameters.tolerance,
            )
        self.set_network(network)
        self.voltage_normalisation = np.float32(
            (parameters.v_max - parameters.v_min) / 2 * self.episode_length
        )
        self.line_normalisation = np.float32(parameters.line_mva_limit * self.episode_length)

    def network_step(self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None):
        power_flow = self.network.solve_pf(
            meter_p_kW, meter_q_kVAr, solver_state=state.network_state,
            adjoint_diagnostic=adjoint_diagnostic,
        )
        measurements = power_flow.measurements
        voltage = measurements.bus_voltage_pu
        next_state = state.replace(
            network_state=power_flow.solver_state,
            substation_p_kW=power_flow.substation_p_kW,
            v_min_A=jnp.min(voltage), v_max_A=jnp.max(voltage),
            v_min_B=jnp.min(voltage), v_max_B=jnp.max(voltage),
            v_min_C=jnp.min(voltage), v_max_C=jnp.max(voltage),
            max_line_loading=jnp.max(measurements.line_flow_MVA),
        )
        device_voltage = voltage[self.network.meter_to_bus[self.device_to_agent]]
        return next_state, power_flow, device_voltage

    def costs(self, previous_state, actions, device_output, agent_metrics,
              power_flow_output, next_state):
        costs = super().costs(previous_state, actions, device_output, agent_metrics,
                              power_flow_output, next_state)
        # A failed AC solve invalidates this comparison just as runpp raises.
        return costs.replace(normalised_global_extra=jnp.where(
            power_flow_output.status.converged, costs.normalised_global_extra, jnp.nan,
        ))

    def constraints(self, previous_state, actions, device_output, agent_metrics,
                    power_flow_output, next_state):
        constraints = super().constraints(previous_state, actions, device_output,
                                         agent_metrics, power_flow_output, next_state)
        transmission = self.network.transmission
        voltage = power_flow_output.measurements.bus_voltage_pu[
            transmission.voltage_constraint_indices
        ]
        voltage_violation, voltage_margin = self._two_sided_constraint(
            jnp.max(self.environment_parameters.v_min - voltage),
            jnp.max(voltage - self.environment_parameters.v_max),
        )
        line_margin = jnp.max(power_flow_output.measurements.line_flow_MVA) - (
            self.environment_parameters.line_mva_limit
        )
        line_violation = jax.nn.relu(line_margin)
        return constraints.replace(
            normalised_global_violations={
                "transmission_voltage": voltage_violation / self.voltage_normalisation,
                "transmission_lineflow": line_violation / self.line_normalisation,
            },
            normalised_global_margins={
                "transmission_voltage": voltage_margin / self.voltage_normalisation,
                "transmission_lineflow": line_margin / self.line_normalisation,
            },
            raw_global_violations={"transmission_voltage_pu": voltage_violation,
                                   "transmission_lineflow_mva": line_violation},
            raw_global_margins={"transmission_voltage_pu": voltage_margin,
                               "transmission_lineflow_mva": line_margin},
            global_applicability={name: power_flow_output.status.converged
                                  for name in self.global_constraint_names},
        )
