"""Contract tests for local, build-time-selected network blocks."""

from __future__ import annotations

import chex
from flax import struct
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
import subprocess
import sys

from sageflex.networks import (
    CopperPlateNetwork,
    CopperPlateMeasurements,
    DistributionNetwork,
    DistributionMeasurements,
    NetworkNumericBounds,
    PowerFlowOutput,
    SolverStatus,
    TransmissionDistributionNetwork,
)
from sageflex.networks.api import validate_meter_injections
from sageflex.networks.transmission import TransmissionMeasurements
from sageflex.networks import TransmissionNetwork
from sageflex.networks.transmission_nr_sparse import load_transmission_case
from sageflex.envs.distnet_env import (
    DistNetEnv,
    EnvironmentParameters as DistNetParameters,
)
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters, HEMS
from sageflex.viz_tools.grid import build_network_trace
from sageflex.evaluation.rollouts import collect_rollout
from sageflex.viz_tools.rollout_plots import plot_rollout

from .test_env_base import (
    _battery_cfg,
    _episode_step,
    _provider_for,
    _params,
    _single_agent_env,
)


def test_power_flow_module_import_does_not_change_global_precision_or_warnings() -> (
    None
):
    script = """
import warnings
import jax
from jax.experimental import sparse
import matplotlib.pyplot
import numpy
import pandas
import scipy

before_x64 = bool(jax.config.jax_enable_x64)
before_filters = list(warnings.filters)
import sageflex.networks.Network_3ph_pf
import sageflex.networks.Network_3ph_pf_jax
import sageflex.networks.transmission_nr_sparse
assert bool(jax.config.jax_enable_x64) == before_x64
assert warnings.filters == before_filters
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("network_name", ["ieee13", "ieee123", "4Bus-DY-Bal"])
def test_profile_targets_match_the_feeder_without_building_power_flow(network_name, monkeypatch):
    from types import SimpleNamespace
    from sageflex.networks.Network_3ph_pf import Network_3ph

    def unexpected_setup(*args, **kwargs):
        pytest.fail("Reading fixed demand must not build the admittance matrix")

    expected = DistributionNetwork.create(network_name=network_name).profile_requirements
    monkeypatch.setattr(Network_3ph, "update_YandZ", unexpected_setup)
    config = SimpleNamespace(network_name=network_name)
    assert DistNetEnv.network_profile_requirements(config) == expected


def test_standalone_distribution_loads_support_jit_vmap_and_grad():
    network = DistributionNetwork.create()
    assert network.distribution_power_flow == "implicit_zbus"
    assert network.distribution_linear_solver == "native_lu"
    assert network.meter_to_bus.shape == (0,)
    nominal = jax.jit(network.solve_pf)()
    wye_kVA = network.feeder.base_sw / 1000.0
    delta_kVA = network.feeder.base_sd / 1000.0

    def solve(scale):
        return network.solve_pf(
            wye_load_kVA=wye_kVA * scale,
            delta_load_kVA=delta_kVA * scale,
        )

    explicit = solve(jnp.float64(1.0))
    assert bool(nominal.status.converged)
    assert bool(explicit.status.converged)
    np.testing.assert_allclose(
        explicit.measurements.bus_voltage_pu,
        nominal.measurements.bus_voltage_pu,
        atol=2e-7,
    )
    scales = jnp.asarray([0.8, 1.0], dtype=jnp.float64)
    batched = jax.jit(jax.vmap(solve))(scales)
    assert np.all(batched.status.converged)
    np.testing.assert_allclose(batched.substation_p_kW[1], nominal.substation_p_kW)
    gradient = jax.jit(jax.grad(lambda scale: solve(scale).substation_p_kW))(scales[0])
    difference = jnp.float64(0.001)
    finite_difference = (
        solve(scales[0] + difference).substation_p_kW
        - solve(scales[0] - difference).substation_p_kW
    ) / (2 * difference)
    np.testing.assert_allclose(gradient, finite_difference, rtol=2e-3)


def test_standalone_transmission_preserves_case_bus_types_and_warm_start():
    case = load_transmission_case("case14")
    network = TransmissionNetwork.create()
    assert network.transmission_linear_solver == "native_lu"
    np.testing.assert_array_equal(network.bus_ids, case.bus[:, 0])
    np.testing.assert_array_equal(network.slack_idx, case.slack_idx)
    np.testing.assert_array_equal(network.pv_idx, case.pv_idx)
    np.testing.assert_array_equal(network.pq_idx, case.pq_idx)
    p, q = network.specified_power()
    np.testing.assert_allclose(p, case.p_inj, atol=1e-15)
    np.testing.assert_allclose(q, case.q_inj, atol=1e-15)
    cold = jax.jit(network.solve_pf)()
    warm = jax.jit(network.solve_pf)(p, q, solver_state=cold.solver_state)
    assert bool(cold.status.converged) and bool(warm.status.converged)
    assert warm.solver_state == ()  # Native NR does not retain voltage guesses.
    np.testing.assert_array_equal(
        warm.measurements.bus_voltage_pu, cold.measurements.bus_voltage_pu
    )
    voltage = np.asarray(cold.measurements.bus_voltage_pu) * np.exp(
        1j * np.asarray(cold.measurements.bus_angle_rad)
    )
    power = voltage * np.conj(case.ybus @ voltage)
    np.testing.assert_allclose(
        power.real[np.r_[case.pv_idx, case.pq_idx]],
        case.p_inj[np.r_[case.pv_idx, case.pq_idx]],
        atol=2e-5,
    )
    np.testing.assert_allclose(
        power.imag[case.pq_idx], case.q_inj[case.pq_idx], atol=2e-5
    )
    np.testing.assert_allclose(
        cold.substation_p_kW,
        power.real[case.slack_idx].sum() * case.base_mva * 1000,
        rtol=1e-6,
    )


def test_transmission_default_budget_allows_slow_convergence(monkeypatch):
    """Allow more than 20 updates while preserving an explicit smaller cap."""
    monkeypatch.setenv("PF_NR_DAMPING", "0.2")
    network = TransmissionNetwork.create()
    default_solve = jax.jit(network.solve_pf)()
    limited_solve = jax.jit(lambda: network.solve_pf(max_iterations=20))()
    assert bool(default_solve.status.converged)
    assert 20 < int(default_solve.status.iterations) < 100
    assert not bool(limited_solve.status.converged)
    assert int(limited_solve.status.iterations) == 20


def test_standalone_coupled_network_needs_no_agent_or_episode_configuration():
    distribution = DistributionNetwork.create(feeder_base_load_scale=0.2)
    transmission = TransmissionNetwork.create(
        connection_bus=(9, 10),
        distribution_power_scale=(2.0, 3.0),
    )
    network = TransmissionDistributionNetwork.create(
        distributions=(distribution, distribution),
        transmission=transmission,
    )
    solved = jax.jit(network.solve_pf)()
    assert bool(solved.status.converged)
    assert network.feeder_groups == ((0, 1),)
    np.testing.assert_array_equal(network.meter_to_bus, np.empty((0,), dtype=np.int32))
    independent = distribution.solve_pf()
    np.testing.assert_allclose(
        solved.measurements.feeder_p_kW,
        np.repeat(independent.substation_p_kW, 2),
        rtol=1e-6,
    )

    # A different static load scale is a valid physical model, not a stack error.
    lighter = distribution.replace(
        feeder=distribution.feeder.replace(
            feeder_base_load_scale=0.1,
            base_sl=distribution.feeder.base_sl * 0.5,
            base_sw=distribution.feeder.base_sw * 0.5,
            base_sd=distribution.feeder.base_sd * 0.5,
        )
    )
    mixed = TransmissionDistributionNetwork.create(
        distributions=(distribution, lighter),
        transmission=transmission,
    )
    assert mixed.feeder_groups == ((0,), (1,))
    mixed_pf = jax.jit(mixed.solve_pf)()
    assert bool(mixed_pf.status.converged)
    np.testing.assert_allclose(
        mixed_pf.measurements.feeder_p_kW[1],
        lighter.solve_pf().substation_p_kW,
        rtol=1e-6,
    )


@struct.dataclass
class LossyCopperMeasurements(CopperPlateMeasurements):
    """One network-specific scalar; no fake voltage or line arrays."""

    loss_kW: chex.Array  # float32 scalar


@struct.dataclass
class LossyCopperNetwork:
    """Tiny extension network used without defining another environment class."""

    meter_to_bus: chex.Array  # int32 (A,)
    loss_fraction: float = struct.field(pytree_node=False, default=0.05)
    substation_import_limit_kW: float = struct.field(pytree_node=False, default=10.0)
    substation_export_limit_kW: float = struct.field(pytree_node=False, default=8.0)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def injection_component_abs_limit(self) -> np.float32:
        safe = np.float32(np.finfo(np.float32).max / (1.0 + self.loss_fraction))
        return np.nextafter(safe, np.float32(0.0), dtype=np.float32)

    @staticmethod
    def initial_solver_state() -> tuple:
        return ()

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        exact_p_bound = float(aggregate_p_abs_kW) * (1.0 + self.loss_fraction)
        p_bound = np.float32(exact_p_bound)
        if float(p_bound) < exact_p_bound:
            p_bound = np.nextafter(
                p_bound,
                np.float32(np.inf),
                dtype=np.float32,
            )
        return NetworkNumericBounds(
            substation_p_abs_kW=p_bound,
            substation_q_abs_kVAr=np.float32(aggregate_q_abs_kVAr),
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )

    def solve_pf(
        self, p_kW, q_kVAr, *, solver_state=None, fixed_demand_scale=None
    ) -> PowerFlowOutput:
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, int(self.meter_to_bus.shape[0])
        )
        loss_kW = jnp.sum(jnp.abs(p_kW)) * self.loss_fraction
        substation_p_kW = jnp.sum(p_kW, dtype=jnp.float32) + loss_kW
        substation_q_kVAr = jnp.sum(q_kVAr, dtype=jnp.float32)
        finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(p_kW)),
                    jnp.all(jnp.isfinite(q_kVAr)),
                    jnp.isfinite(substation_p_kW),
                    jnp.isfinite(substation_q_kVAr),
                    jnp.isfinite(loss_kW),
                )
            )
        )
        return PowerFlowOutput(
            solver_state=(),
            substation_p_kW=substation_p_kW,
            substation_q_kVAr=substation_q_kVAr,
            status=SolverStatus(
                converged=jnp.asarray(finite, dtype=jnp.bool_),
                residual=jnp.where(finite, 0.0, jnp.inf).astype(jnp.float32),
                iterations=jnp.asarray(1, dtype=jnp.int32),
            ),
            measurements=LossyCopperMeasurements(
                loss_kW=jnp.asarray(loss_kW, dtype=jnp.float32)
            ),
        )


@struct.dataclass
class LimitedLossyCopperNetwork(LossyCopperNetwork):
    """Lossy network with a configurable exact construction domain."""

    component_limit: float = struct.field(pytree_node=False, default=10.0)

    @property
    def injection_component_abs_limit(self) -> np.float32:
        return np.float32(self.component_limit)


@struct.dataclass
class PythonLimitLossyCopperNetwork(LossyCopperNetwork):
    """Invalid network returning a Python float instead of exact np.float32."""

    @property
    def injection_component_abs_limit(self) -> float:
        return 10.0


@struct.dataclass
class PythonOutputBoundCopperNetwork(LossyCopperNetwork):
    """Invalid network returning a Python output-bound scalar."""

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        del aggregate_p_abs_kW
        return NetworkNumericBounds(
            substation_p_abs_kW=1.0,
            substation_q_abs_kVAr=np.float32(aggregate_q_abs_kVAr),
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )


@struct.dataclass
class FailedCopperNetwork(LossyCopperNetwork):
    """Finite failed solve used to verify the declared failure policy."""

    def solve_pf(
        self, p_kW, q_kVAr, *, solver_state=None, fixed_demand_scale=None
    ) -> PowerFlowOutput:
        step = super().solve_pf(
            p_kW,
            q_kVAr,
            solver_state=solver_state,
            fixed_demand_scale=fixed_demand_scale,
        )
        return step.replace(
            status=SolverStatus(
                converged=jnp.asarray(False, dtype=jnp.bool_),
                residual=jnp.asarray(2.0, dtype=jnp.float32),
                iterations=jnp.asarray(3, dtype=jnp.int32),
            )
        )


@struct.dataclass
class MalformedCopperNetwork(LossyCopperNetwork):
    """Network block variants used to lock the common PowerFlowOutput boundary."""

    fault: str = struct.field(pytree_node=False, default="return_type")

    def solve_pf(self, p_kW, q_kVAr, *, solver_state=None, fixed_demand_scale=None):
        result = super().solve_pf(
            p_kW,
            q_kVAr,
            solver_state=solver_state,
            fixed_demand_scale=fixed_demand_scale,
        )
        if self.fault == "return_type":
            return (result,)
        if self.fault == "status_type":
            return result.replace(status=())
        if self.fault == "state_signature":
            return result.replace(solver_state=jnp.asarray(0.0, dtype=jnp.float32))
        if self.fault == "substation_p":
            return result.replace(substation_p_kW=jnp.asarray(0, dtype=jnp.int32))
        if self.fault == "substation_q":
            return result.replace(substation_q_kVAr=jnp.zeros((1,), dtype=jnp.float32))
        if self.fault == "converged":
            return result.replace(
                status=result.status.replace(converged=jnp.asarray(1, dtype=jnp.int32))
            )
        if self.fault == "residual":
            return result.replace(
                status=result.status.replace(residual=jnp.asarray(0, dtype=jnp.int32))
            )
        if self.fault == "iterations":
            return result.replace(
                status=result.status.replace(
                    iterations=jnp.asarray(1.0, dtype=jnp.float32)
                )
            )
        raise AssertionError(f"Unknown test fault: {self.fault}")


@struct.dataclass
class FixedMeasurementDistributionNetwork(DistributionNetwork):
    """Distribution subclass proving visualisation reuses the selected network."""

    def solve_pf(
        self, p_kW, q_kVAr, *, solver_state=None, fixed_demand_scale=None
    ) -> PowerFlowOutput:
        step = super().solve_pf(
            p_kW,
            q_kVAr,
            solver_state=solver_state,
            fixed_demand_scale=fixed_demand_scale,
        )
        measurements = step.measurements
        return step.replace(
            measurements=DistributionMeasurements(
                bus_voltage_pu=jnp.full_like(measurements.bus_voltage_pu, 0.99),
                line_current_A=jnp.full_like(measurements.line_current_A, 7.0),
                meter_voltage_pu=jnp.full_like(measurements.meter_voltage_pu, 0.99),
            )
        )


@struct.dataclass
class OutOfDomainDistributionNetwork(DistributionNetwork):
    """Network block that lies about an out-of-domain measurement being successful."""

    def solve_pf(
        self, p_kW, q_kVAr, *, solver_state=None, fixed_demand_scale=None
    ) -> PowerFlowOutput:
        step = super().solve_pf(
            p_kW,
            q_kVAr,
            solver_state=solver_state,
            fixed_demand_scale=fixed_demand_scale,
        )
        maximum = jnp.asarray(np.finfo(np.float32).max, dtype=jnp.float32)
        measurements = step.measurements
        return step.replace(
            status=step.status.replace(converged=jnp.asarray(True, dtype=jnp.bool_)),
            measurements=measurements.replace(
                bus_voltage_pu=jnp.full_like(
                    measurements.bus_voltage_pu,
                    maximum,
                ),
                meter_voltage_pu=jnp.full_like(
                    measurements.meter_voltage_pu,
                    maximum,
                ),
            ),
        )


@struct.dataclass
class CounterNetworkState:
    """One dynamic scalar used to prove coupled state is retained."""

    count: chex.Array  # int32 scalar


@struct.dataclass
class CounterDistributionNetwork:
    """Minimal stateful distribution network for coupled scan regression."""

    meter_to_bus: chex.Array  # int32 (A,)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def injection_component_abs_limit(self) -> np.float32:
        return np.float32(np.finfo(np.float32).max)

    @staticmethod
    def initial_solver_state() -> CounterNetworkState:
        return CounterNetworkState(jnp.asarray(0, dtype=jnp.int32))

    @staticmethod
    def numeric_bounds(
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        return NetworkNumericBounds(
            substation_p_abs_kW=np.float32(aggregate_p_abs_kW),
            substation_q_abs_kVAr=np.float32(aggregate_q_abs_kVAr),
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )

    def solve_pf(
        self, p_kW, q_kVAr, *, solver_state=None, fixed_demand_scale=None
    ) -> PowerFlowOutput:
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, int(self.meter_to_bus.shape[0])
        )
        next_state = solver_state.replace(count=solver_state.count + 1)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return PowerFlowOutput(
            solver_state=next_state,
            substation_p_kW=jnp.sum(p_kW, dtype=jnp.float32),
            substation_q_kVAr=jnp.sum(q_kVAr, dtype=jnp.float32),
            status=SolverStatus(
                converged=jnp.asarray(True, dtype=jnp.bool_),
                residual=zero,
                iterations=jnp.asarray(1, dtype=jnp.int32),
            ),
            measurements=DistributionMeasurements(
                bus_voltage_pu=jnp.ones((1,), dtype=jnp.float32),
                line_current_A=jnp.zeros((1, 3), dtype=jnp.float32),
                meter_voltage_pu=jnp.ones(self.meter_to_bus.shape, dtype=jnp.float32),
            ),
        )


@struct.dataclass
class FixedTransmissionCore:
    """Finite stateless transmission result for coupled state tests."""

    p_inj_base: chex.Array  # float64 (N_bus,)
    branch_from: chex.Array  # int32 (N_line,)
    is_converged: bool = struct.field(pytree_node=False, default=True)

    fixed_demand_indices: chex.Array = struct.field(
        default_factory=lambda: jnp.zeros((0,), dtype=jnp.int32)
    )

    @staticmethod
    def initial_solver_state():
        return ()

    connection_bus_index: tuple = struct.field(pytree_node=False, default=(0,))
    distribution_power_scale: float = struct.field(pytree_node=False, default=1.0)
    fixed_load_mw: tuple = struct.field(pytree_node=False, default=(0.0,))
    base_mva: float = struct.field(pytree_node=False, default=100.0)

    def specified_power(self, fixed_demand_scale=None):
        return self.p_inj_base, jnp.zeros_like(self.p_inj_base)

    def solve_pf(
        self,
        p_inj_pu,
        q_inj_pu,
        *,
        solver_state=None,
        max_iterations,
        convergence_tolerance,
    ):
        return PowerFlowOutput(
            solver_state=solver_state,
            substation_p_kW=jnp.float32(0),
            substation_q_kVAr=jnp.float32(0),
            status=SolverStatus(
                converged=jnp.asarray(self.is_converged),
                residual=jnp.float32(0),
                iterations=jnp.asarray(max_iterations, dtype=jnp.int32),
            ),
            measurements=TransmissionMeasurements(
                bus_voltage_pu=jnp.ones(self.p_inj_base.shape, dtype=jnp.float32),
                bus_angle_rad=jnp.zeros(self.p_inj_base.shape, dtype=jnp.float32),
                line_flow_MVA=jnp.zeros(self.branch_from.shape, dtype=jnp.float32),
            ),
        )


def _component_limit_env(component_limit: np.float32) -> HEMS:
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(max_power=1.0)],
        }
    ]
    provider = _provider_for(configs)
    provider.passive_net_max_abs_by_agent = np.zeros((1,), dtype=np.float32)
    network = LimitedLossyCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32),
        component_limit=float(component_limit),
    )
    return HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=provider,
        network=network,
    )


def test_distribution_meter_placement_requires_both_delta_phases() -> None:
    options = dict(
        network_name="ieee13",
        num_meters=2,
        seed=24,
        v_min=0.95,
        v_max=1.05,
        i_limit=300.0,
        feeder_base_load_scale=0.15,
        distribution_derivative="implicit",
    )
    # Bus 646 has B/C but no A, so its BC slot 7 is usable.
    # Wye bus 652 has only A; its slot 27 must not require phase B.
    explicit = DistributionNetwork.create(**options, meter_to_bus=[7, 27])
    np.testing.assert_array_equal(explicit.meter_to_bus, [7, 27])
    sampled = DistributionNetwork.create(**options, meter_to_bus=[None, None])
    # This seed previously selected [10, 8] and failed even at 1 kW.
    assert 8 not in np.asarray(sampled.meter_to_bus)
    for network in (explicit, sampled):
        solved = jax.jit(network.solve_pf)(
            jnp.asarray([1.0, -1.0], dtype=jnp.float32),
            jnp.asarray([0.1, -0.1], dtype=jnp.float32),
        )
        assert bool(solved.status.converged)
        assert bool(jnp.isfinite(solved.substation_p_kW))


def test_feeder_base_load_scale_changes_only_base_injections() -> None:
    common = {
        "network_name": "ieee13",
        "num_meters": 1,
        "seed": 0,
        "v_min": 0.95,
        "v_max": 1.05,
        "i_limit": 300.0,
        "meter_to_bus": [0],
        "distribution_derivative": "implicit",
    }
    lower = DistributionNetwork.create(
        **common,
        feeder_base_load_scale=0.2,
    )
    upper = DistributionNetwork.create(
        **common,
        feeder_base_load_scale=0.4,
    )

    assert lower.meter_to_bus.tolist() == upper.meter_to_bus.tolist()
    assert lower.numeric_precision.requires_jax_x64
    assert lower.numeric_precision.solver_real_dtype == "float64"
    assert lower.numeric_precision.solver_complex_dtype == "complex128"
    assert bool(jax.config.jax_enable_x64)
    assert lower.feeder.feeder_base_load_scale == pytest.approx(0.2)
    assert upper.feeder.feeder_base_load_scale == pytest.approx(0.4)
    np.testing.assert_allclose(upper.feeder.base_sl, lower.feeder.base_sl * 2.0)
    np.testing.assert_allclose(upper.feeder.base_sw, lower.feeder.base_sw * 2.0)
    np.testing.assert_allclose(upper.feeder.base_sd, lower.feeder.base_sd * 2.0)


def _one_step_distribution_env(
    network_cls: type[DistributionNetwork],
    *,
    v_min: float = 0.95,
    v_max: float = 1.05,
) -> DistNetEnv:
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(device_name="battery")],
        }
    ]
    network = network_cls.create(
        network_name="ieee13",
        num_meters=1,
        seed=0,
        v_min=v_min,
        v_max=v_max,
        i_limit=300.0,
        feeder_base_load_scale=0.2,
        meter_to_bus=[0],
        distribution_derivative="implicit",
    )
    return DistNetEnv(
        agent_configs=configs,
        hours=1,
        dt=1.0,
        network_name="ieee13",
        environment_parameters=DistNetParameters(
            capacity_scale=1.0,
            v_min=v_min,
            v_max=v_max,
        ),
        episode_provider=_provider_for(
            configs,
            episode_length=1,
            network_requirements=network.profile_requirements,
        ),
        network=network,
    )


def test_distribution_marks_measurements_outside_declared_domain_failed() -> None:
    env = _one_step_distribution_env(OutOfDomainDistributionNetwork)
    episode_step = _episode_step(env.episode_provider, 0)
    state, _ = env.reset(jax.random.PRNGKey(0), episode_step)

    _, time_step, telemetry = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.asarray([0.0], dtype=jnp.float32)},
        episode_step,
    )

    assert bool(time_step.terminated)
    assert not bool(time_step.constraints.global_applicability["voltage"])
    assert not bool(telemetry["network_solver_converged"])


def test_distribution_normal_measurements_keep_public_values_finite() -> None:
    env = _one_step_distribution_env(FixedMeasurementDistributionNetwork)
    episode_step = _episode_step(env.episode_provider, 0)
    state, _ = env.reset(jax.random.PRNGKey(0), episode_step)

    _, time_step = env.step(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.asarray([0.0], dtype=jnp.float32)},
        episode_step,
    )

    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(time_step)
        if getattr(leaf, "dtype", None) == jnp.float32
    )


@pytest.mark.parametrize(
    ("p_kW", "expected_violation_kW", "expected_margin_kW"),
    (
        (12.0, 2.0, 2.0),
        (-10.0, 2.0, 2.0),
        (3.0, 0.0, -7.0),
        (10.0, 0.0, 0.0),
        (-8.0, 0.0, 0.0),
    ),
    ids=(
        "import-overflow",
        "export-overflow",
        "interior",
        "import-boundary",
        "export-boundary",
    ),
)
def test_copper_plate_capacity_outputs_match_frozen_golden_values(
    p_kW: float,
    expected_violation_kW: float,
    expected_margin_kW: float,
):
    network = CopperPlateNetwork.create(
        num_meters=1,
        substation_import_limit_kW=10.0,
        substation_export_limit_kW=8.0,
    )
    env = _single_agent_env(network=network)
    power_flow_output = network.solve_pf(
        jnp.asarray([p_kW], dtype=jnp.float32),  # float32 (A,)
        jnp.zeros((1,), dtype=jnp.float32),  # float32 (A,)
    )
    state, _ = env.reset(jax.random.PRNGKey(0), _episode_step(env.episode_provider, 0))
    actions = {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }
    device_output = env.device_step(state, jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    metrics = env.aggregate_agent_metrics(state, device_output.buffers)
    output = env.constraints(state, actions, device_output, metrics, power_flow_output, state)

    np.testing.assert_allclose(power_flow_output.substation_p_kW, p_kW)
    np.testing.assert_allclose(
        output.raw_global_violations["substation_kW"], expected_violation_kW
    )
    np.testing.assert_allclose(
        output.raw_global_margins["substation_kW"], expected_margin_kW
    )
    np.testing.assert_allclose(
        output.normalised_global_violations["substation"],
        expected_violation_kW / 240.0,
    )
    np.testing.assert_allclose(
        output.normalised_global_margins["substation"],
        expected_margin_kW / 240.0,
    )
    assert bool(output.global_applicability["substation"])


def test_network_block_boundary_locks_import_positive_float32_meter_arrays():
    network = LossyCopperNetwork(meter_to_bus=jnp.asarray([2, 4], dtype=jnp.int32))
    result = jax.jit(network.solve_pf)(
        jnp.asarray([2.0, -1.0], dtype=jnp.float32),  # float32 (A,)
        jnp.asarray([0.4, -0.1], dtype=jnp.float32),  # float32 (A,)
    )

    np.testing.assert_allclose(result.substation_p_kW, 1.15)
    np.testing.assert_allclose(result.substation_q_kVAr, 0.3)
    np.testing.assert_allclose(result.measurements.loss_kW, 0.15)


def test_copper_plate_marks_finite_input_sum_overflow_as_failed() -> None:
    network = CopperPlateNetwork.create(
        num_meters=2,
        substation_import_limit_kW=10.0,
        substation_export_limit_kW=8.0,
    )
    maximum = jnp.finfo(jnp.float32).max
    result = network.solve_pf(
        jnp.asarray([maximum, maximum], dtype=jnp.float32),
        jnp.zeros((2,), dtype=jnp.float32),
    )

    assert bool(jnp.isinf(result.substation_p_kW))
    assert not bool(result.status.converged)
    assert bool(jnp.isinf(result.status.residual))
    assert result.status.converged.dtype == jnp.bool_
    assert result.status.residual.dtype == jnp.float32
    assert result.status.iterations.dtype == jnp.int32


@pytest.mark.parametrize("network_name", ("ieee13", "eulv_reduced", "ieee123"))
def test_sparse_y_build_preserves_sensitivity_without_retaining_impedance(network_name):
    """Different legacy loaders must initialize correctly without retaining Znet."""
    options = dict(
        network_name=network_name,
        num_meters=1,
        seed=0,
        meter_to_bus=[None],
        v_min=0.95,
        v_max=1.05,
        i_limit=300.0,
        feeder_base_load_scale=0.2,
        distribution_derivative="implicit",
    )
    explicit = DistributionNetwork.create(
        **options, distribution_power_flow="explicit_zbus",
        distribution_linear_solver="native_bicgstab",
    )
    implicit = DistributionNetwork.create(
        **options, distribution_power_flow="implicit_zbus"
    )
    assert explicit.feeder.pf_model.Z_jax is not None
    assert implicit.feeder.pf_model.Z_jax is None
    assert not hasattr(implicit.feeder.pf_model, "Z")
    assert not hasattr(implicit.feeder.pf_model, "Znet")
    np.testing.assert_array_equal(
        explicit.feeder.agent_voltage_sensitivity,
        implicit.feeder.agent_voltage_sensitivity,
    )


def test_sparse_y_rejects_unrolled_distribution_derivative() -> None:
    with pytest.raises(
        ValueError,
        match="implicit_zbus.*requires.*implicit",
    ):
        DistributionNetwork.create(
            network_name="ieee13",
            num_meters=1,
            seed=0,
            v_min=0.95,
            v_max=1.05,
            i_limit=300.0,
            feeder_base_load_scale=0.2,
            meter_to_bus=[0],
            distribution_derivative="unrolled",
            distribution_power_flow="implicit_zbus",
        )


def test_sparse_y_solver_rejects_direct_unrolled_call() -> None:
    from sageflex.networks.Network_3ph_pf_jax import Network_3ph_jax

    solver = Network_3ph_jax(power_flow="implicit_zbus")
    _, wye_power, delta_power = solver.get_zbus_pf_inps_from_bus_df()
    with pytest.raises(ValueError, match="implicit_zbus requires the implicit"):
        solver.zbus_pf_jax_imp(
            S_PQ_wye=wye_power,
            S_PQ_del=delta_power,
            method="unrolled",
        )


def test_unrolled_derivative_reports_fixed_step_failure_status() -> None:
    network = DistributionNetwork.create(
        network_name="ieee13",
        num_meters=1,
        seed=0,
        v_min=0.95,
        v_max=1.05,
        i_limit=300.0,
        feeder_base_load_scale=0.2,
        meter_to_bus=[0],
        distribution_power_flow="explicit_zbus",
        distribution_linear_solver="native_bicgstab",
        distribution_derivative="unrolled",
    )
    result = network.solve_pf(
        jnp.asarray([1.0e5], dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.float32),
    )

    assert not bool(result.status.converged)
    assert bool(jnp.isfinite(result.status.residual))
    assert float(result.status.residual) > max(
        network.feeder.pf_model.tol_v,
        network.feeder.pf_model.tol_i,
    )
    assert int(result.status.iterations) == min(
        network.feeder.pf_model.N_iter,
        20,
    )

    implicit_network = network.replace(distribution_derivative="implicit")

    def failed_slack_power(active_power_kW):
        failed_step = implicit_network.solve_pf(
            jnp.reshape(active_power_kW, (1,)).astype(jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
        return failed_step.substation_p_kW

    failed_gradient = jax.grad(failed_slack_power)(jnp.float32(1.0e5))
    assert bool(jnp.isnan(failed_gradient))


def test_new_network_block_requires_no_new_environment_class():
    network = LossyCopperNetwork(meter_to_bus=jnp.asarray([0], dtype=jnp.int32))
    env = _single_agent_env(network=network)
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    _, time_step = env.step(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.asarray([0.0], dtype=jnp.float32)},
        _episode_step(env.episode_provider, 1),
    )

    assert type(env).__name__ == "HEMS"
    assert not bool(time_step.terminated)


def test_coupled_network_block_retains_stateful_distribution_state_under_scan():
    network = TransmissionDistributionNetwork(
        distributions=(
            CounterDistributionNetwork(meter_to_bus=jnp.asarray([0], dtype=jnp.int32)),
        ),
        meter_indices=(jnp.asarray([0], dtype=jnp.int32),),
        demand_indices=(jnp.zeros((0,), dtype=jnp.int32),),
        feeder_groups=((0,),),
        feeder_names=("counter",),
        transmission=FixedTransmissionCore(
            p_inj_base=jnp.ones((2,), dtype=jnp.float64),
            branch_from=jnp.asarray([0], dtype=jnp.int32),
        ),
        transmission_max_iterations=2,
        transmission_tolerance=1.0e-5,
    )
    meter_p = jnp.asarray([1.0], dtype=jnp.float32)
    meter_q = jnp.asarray([0.0], dtype=jnp.float32)

    eager = network.solve_pf(meter_p, meter_q)
    compiled = jax.jit(network.solve_pf)(
        meter_p, meter_q, solver_state=eager.solver_state
    )

    def scan_step(state, _):
        result = network.solve_pf(meter_p, meter_q, solver_state=state)
        return result.solver_state, result.solver_state.distribution[0].count

    final_state, counts = jax.lax.scan(
        scan_step,
        network.initial_solver_state(),
        xs=None,
        length=4,
    )

    assert int(eager.solver_state.distribution[0].count) == 1
    assert int(compiled.solver_state.distribution[0].count) == 2
    np.testing.assert_array_equal(counts, np.asarray([1, 2, 3, 4]))
    assert int(final_state.distribution[0].count) == 4

    failed = network.replace(
        transmission=network.transmission.replace(is_converged=False)
    )
    assert not bool(failed.solve_pf(meter_p, meter_q).status.converged)


def test_custom_copper_network_block_uses_task_defined_substation_plot(
    tmp_path,
    monkeypatch,
) -> None:
    network = LossyCopperNetwork(meter_to_bus=jnp.asarray([0], dtype=jnp.int32))
    env = _single_agent_env(network=network)

    def zero_action(time_step, state, key):
        del time_step, state
        return {"home_0": jnp.zeros((1,), dtype=jnp.float32)}, key

    rollout = collect_rollout(
        env,
        zero_action,
        jax.random.PRNGKey(0),
        episode_index=0,
    )
    output_path = tmp_path / "custom-copper-rollout.png"
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    plot_rollout(env, rollout, save_path=output_path)

    assert output_path.is_file()
    assert "Substation Power (kW)" in {axis.get_ylabel() for axis in plt.gcf().axes}
    plt.close(plt.gcf())


def test_grid_trace_uses_original_measurements_without_another_solve(
    monkeypatch,
) -> None:
    network = FixedMeasurementDistributionNetwork.create(
        network_name="ieee13",
        num_meters=1,
        seed=0,
        v_min=0.95,
        v_max=1.05,
        i_limit=300.0,
        feeder_base_load_scale=0.2,
        meter_to_bus=[0],
        distribution_derivative="implicit",
    )
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(device_name="battery")],
        }
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        network_name="ieee13",
        environment_parameters=DistNetParameters(capacity_scale=1.0),
        episode_provider=_provider_for(
            configs,
            network_requirements=network.profile_requirements,
        ),
        network=network,
    )

    def zero_action(time_step, state, key):
        del time_step, state
        return {"home_0": jnp.zeros((1,), dtype=jnp.float32)}, key

    rollout = collect_rollout(
        env,
        zero_action,
        jax.random.PRNGKey(0),
        episode_index=0,
        num_steps=2,
        include_grid_telemetry=True,
    )

    def forbidden_step(*_args, **_kwargs):
        raise AssertionError("grid consumer re-ran the network block")

    monkeypatch.setattr(FixedMeasurementDistributionNetwork, "solve_pf", forbidden_step)

    trace = build_network_trace(env, rollout)

    np.testing.assert_allclose(trace.device_voltages, 0.99)
    np.testing.assert_allclose(trace.line_currents, 7.0)


def test_failed_solver_reports_failure_and_applies_only_explicit_penalty():
    network = FailedCopperNetwork(meter_to_bus=jnp.asarray([0], dtype=jnp.int32))
    env = _single_agent_env(network=network)
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    _, time_step, telemetry = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.asarray([0.0], dtype=jnp.float32)},
        _episode_step(env.episode_provider, 1),
    )

    assert bool(time_step.terminated)
    assert float(time_step.rewards["home_0"]) == 0.0
    assert float(time_step.costs.normalised_global_extra) == 0.0
    assert "network_failure" not in time_step.constraints.normalised_global_violations
    assert not bool(time_step.constraints.global_applicability["substation"])
    assert not bool(telemetry["network_solver_converged"])
    assert float(telemetry["network_solver_residual"]) == 2.0
    assert int(telemetry["network_solver_iterations"]) == 3

    penalised_env = _single_agent_env(
        network=network,
        environment_parameters=_params(solver_failure_penalty=1.0),
    )
    penalised_state, _ = penalised_env.reset(
        jax.random.PRNGKey(0),
        _episode_step(penalised_env.episode_provider, 0),
    )
    _, penalised_step = penalised_env.step(
        jax.random.PRNGKey(1),
        penalised_state,
        {"home_0": jnp.asarray([0.0], dtype=jnp.float32)},
        _episode_step(penalised_env.episode_provider, 1),
    )
    assert float(penalised_step.rewards["home_0"]) <= -1.0
    assert float(penalised_step.costs.normalised_global_extra) == 1.0
    assert float(penalised_step.costs.raw_global_extra) == 0.0


def test_nonfinite_copper_input_is_reported_without_coercion():
    network = LossyCopperNetwork(meter_to_bus=jnp.asarray([0], dtype=jnp.int32))
    result = network.solve_pf(
        jnp.asarray([jnp.nan], dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.float32),
    )

    assert not bool(result.status.converged)
    assert not bool(jnp.isfinite(result.substation_p_kW))
