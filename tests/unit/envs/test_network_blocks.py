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

from sageflex.envs.networks import (
    CopperPlateNetwork,
    CopperPlateMeasurements,
    DistributionNetwork,
    DistributionMeasurements,
    NetworkNumericBounds,
    NetworkStep,
    SolverStatus,
    StatelessNetworkState,
    TransmissionDistributionNetwork,
)
from sageflex.envs.tools.network_validation import validate_meter_injections
from sageflex.envs.networks.transmission_core import TransmissionSolve
from sageflex.envs.distnet_env import DistNetEnv, EnvironmentParameters as DistNetParameters
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters, HEMS
from sageflex.viz.grid import build_network_trace
from sageflex.viz.rollouts import collect_rollout, plot_rollout

from .test_env_base import (
    _battery_cfg,
    _episode_step,
    _provider_for,
    _params,
    _single_agent_env,
)

from sageflex.envs.tools.grid_runtime import aggregate_agent_metrics


def test_power_flow_module_import_does_not_change_global_precision_or_warnings(
) -> None:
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
    substation_export_limit_kW: float = struct.field(
        pytree_node=False, default=8.0
    )
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def injection_component_abs_limit(self) -> np.float32:
        safe = np.float32(
            np.finfo(np.float32).max / (1.0 + self.loss_fraction)
        )
        return np.nextafter(safe, np.float32(0.0), dtype=np.float32)

    @staticmethod
    def initial_state() -> StatelessNetworkState:
        return StatelessNetworkState()

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        exact_p_bound = float(aggregate_p_abs_kW) * (
            1.0 + self.loss_fraction
        )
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

    def step(self, state, p_kW, q_kVAr, profile_values=None) -> NetworkStep:
        del profile_values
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
        return NetworkStep(
            state=state,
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

    def step(self, state, p_kW, q_kVAr, profile_values=None) -> NetworkStep:
        step = super().step(state, p_kW, q_kVAr, profile_values)
        return step.replace(
            status=SolverStatus(
                converged=jnp.asarray(False, dtype=jnp.bool_),
                residual=jnp.asarray(2.0, dtype=jnp.float32),
                iterations=jnp.asarray(3, dtype=jnp.int32),
            )
        )


@struct.dataclass
class MalformedCopperNetwork(LossyCopperNetwork):
    """Network block variants used to lock the common NetworkStep boundary."""

    fault: str = struct.field(pytree_node=False, default="return_type")

    def step(self, state, p_kW, q_kVAr, profile_values=None):
        result = super().step(state, p_kW, q_kVAr, profile_values)
        if self.fault == "return_type":
            return (result,)
        if self.fault == "status_type":
            return result.replace(status=())
        if self.fault == "state_signature":
            return result.replace(
                state=jnp.asarray(0.0, dtype=jnp.float32)
            )
        if self.fault == "substation_p":
            return result.replace(
                substation_p_kW=jnp.asarray(0, dtype=jnp.int32)
            )
        if self.fault == "substation_q":
            return result.replace(
                substation_q_kVAr=jnp.zeros((1,), dtype=jnp.float32)
            )
        if self.fault == "converged":
            return result.replace(
                status=result.status.replace(
                    converged=jnp.asarray(1, dtype=jnp.int32)
                )
            )
        if self.fault == "residual":
            return result.replace(
                status=result.status.replace(
                    residual=jnp.asarray(0, dtype=jnp.int32)
                )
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

    def step(self, state, p_kW, q_kVAr, profile_values=None) -> NetworkStep:
        step = super().step(state, p_kW, q_kVAr, profile_values)
        measurements = step.measurements
        return step.replace(
            measurements=DistributionMeasurements(
                bus_voltage_pu=jnp.full_like(
                    measurements.bus_voltage_pu, 0.99
                ),
                line_current_A=jnp.full_like(
                    measurements.line_current_A, 7.0
                ),
                meter_voltage_pu=jnp.full_like(
                    measurements.meter_voltage_pu, 0.99
                ),
            )
        )


@struct.dataclass
class OutOfDomainDistributionNetwork(DistributionNetwork):
    """Network block that lies about an out-of-domain measurement being successful."""

    def step(self, state, p_kW, q_kVAr, profile_values=None) -> NetworkStep:
        step = super().step(state, p_kW, q_kVAr, profile_values)
        maximum = jnp.asarray(np.finfo(np.float32).max, dtype=jnp.float32)
        measurements = step.measurements
        return step.replace(
            status=step.status.replace(
                converged=jnp.asarray(True, dtype=jnp.bool_)
            ),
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
class OverwideDistributionNetwork(DistributionNetwork):
    """Network block with a declared successful voltage domain that is too wide."""

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        bounds = super().numeric_bounds(
            aggregate_p_abs_kW,
            aggregate_q_abs_kVAr,
        )
        return NetworkNumericBounds(
            substation_p_abs_kW=bounds.substation_p_abs_kW,
            substation_q_abs_kVAr=bounds.substation_q_abs_kVAr,
            voltage_abs_pu=np.float32(np.finfo(np.float32).max),
            line_current_abs_A=bounds.line_current_abs_A,
            line_flow_abs_MVA=bounds.line_flow_abs_MVA,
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
    def initial_state() -> CounterNetworkState:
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

    def step(self, state, p_kW, q_kVAr, profile_values=None) -> NetworkStep:
        del profile_values
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, int(self.meter_to_bus.shape[0])
        )
        next_state = state.replace(count=state.count + 1)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return NetworkStep(
            state=next_state,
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
                meter_voltage_pu=jnp.ones(
                    self.meter_to_bus.shape, dtype=jnp.float32
                ),
            ),
        )


@struct.dataclass
class FixedTransmissionCore:
    """Finite stateless transmission result for coupled state tests."""

    p_inj_base: chex.Array  # float32 (N_bus,)
    branch_from: chex.Array  # int32 (N_line,)

    fixed_demand_indices: chex.Array = struct.field(
        default_factory=lambda: jnp.zeros((0,), dtype=jnp.int32)
    )

    @staticmethod
    def initial_state():
        return StatelessNetworkState()

    def step(
        self,
        distribution_slack_p_kW,
        fixed_demand_scale=None,
        solver_state=None,
        *,
        max_iterations,
        convergence_tolerance,
    ):
        del distribution_slack_p_kW, fixed_demand_scale, convergence_tolerance
        return TransmissionSolve(
            bus_voltage_pu=jnp.ones_like(self.p_inj_base),
            bus_angle_rad=jnp.zeros_like(self.p_inj_base),
            line_flow_MVA=jnp.zeros(
                self.branch_from.shape, dtype=jnp.float32
            ),
            residual=jnp.asarray(0.0, dtype=jnp.float32),
            iterations=jnp.asarray(max_iterations, dtype=jnp.int32),
            solver_state=solver_state,
        )


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    (
        ("num_meters", True, TypeError),
        ("num_meters", 1.0, TypeError),
        ("num_meters", float("nan"), TypeError),
        ("substation_import_limit_kW", True, TypeError),
        ("substation_import_limit_kW", "10.0", TypeError),
        ("substation_import_limit_kW", float("nan"), ValueError),
        ("substation_import_limit_kW", 1.0e300, ValueError),
        ("substation_export_limit_kW", float("inf"), ValueError),
    ),
)
def test_copper_plate_create_rejects_ambiguous_static_values(
    field: str,
    value: object,
    error_type: type[Exception],
):
    kwargs = {
        "num_meters": 1,
        "substation_import_limit_kW": 10.0,
        "substation_export_limit_kW": 8.0,
    }
    kwargs[field] = value

    with pytest.raises(error_type):
        CopperPlateNetwork.create(**kwargs)


@pytest.mark.parametrize(
    "meter_to_bus",
    (
        jnp.asarray([0.0], dtype=jnp.float32),
        jnp.asarray([[0]], dtype=jnp.int32),
    ),
)
def test_environment_requires_exact_network_block_meter_map(meter_to_bus) -> None:
    network = LossyCopperNetwork(meter_to_bus=meter_to_bus)

    with pytest.raises(ValueError, match="meter_to_bus must be int32"):
        _single_agent_env(network=network)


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


def test_network_block_component_limit_accepts_exact_bound_and_rejects_below() -> None:
    reference = _component_limit_env(np.float32(10.0))
    required = np.float32(reference.network_net_load_abs_bound)

    accepted = _component_limit_env(required)
    assert accepted.network.injection_component_abs_limit == required

    below = np.nextafter(required, np.float32(0.0), dtype=np.float32)
    with pytest.raises(ValueError, match="aggregate P/Q injection"):
        _component_limit_env(below)


def test_network_block_component_limit_requires_exact_float32_scalar() -> None:
    network = PythonLimitLossyCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )

    with pytest.raises(TypeError, match="positive finite float32 scalar"):
        _single_agent_env(network=network)


def test_network_block_output_bounds_require_exact_float32_scalars() -> None:
    network = PythonOutputBoundCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )

    with pytest.raises(
        TypeError,
        match="substation_p_abs_kW.*np.float32",
    ):
        _single_agent_env(network=network)


@pytest.mark.parametrize(
    ("fault", "error_type", "message"),
    (
        ("return_type", TypeError, "return NetworkStep"),
        ("status_type", TypeError, "status must be SolverStatus"),
        ("state_signature", ValueError, "changed its state PyTree"),
        ("substation_p", ValueError, "substation_p_kW"),
        ("substation_q", ValueError, "substation_q_kVAr"),
        ("converged", ValueError, "solver converged"),
        ("residual", ValueError, "solver residual"),
        ("iterations", ValueError, "solver iterations"),
    ),
)
def test_environment_rejects_malformed_network_step(
    fault: str,
    error_type: type[Exception],
    message: str,
) -> None:
    network = MalformedCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32),
        fault=fault,
    )
    env = _single_agent_env(network=network)
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )

    with pytest.raises(error_type, match=message):
        env.step(
            jax.random.PRNGKey(1),
            state,
            {"home_0": jnp.asarray([0.0], dtype=jnp.float32)},
            _episode_step(env.episode_provider, 1),
        )


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    (
        ("v_min", True, TypeError),
        ("v_min", 0.0, ValueError),
        ("v_min", 1.05, ValueError),
        ("v_max", 0.95, ValueError),
        ("v_max", float("inf"), ValueError),
        ("i_limit", 0.0, ValueError),
        ("i_limit", -1.0, ValueError),
        ("i_limit", 1.0e300, ValueError),
        ("feeder_base_load_scale", -1.0, ValueError),
        ("distribution_derivative", "no_grad", ValueError),
    ),
)
def test_distribution_network_rejects_invalid_parameters(
    field: str,
    value: object,
    error_type: type[Exception],
) -> None:
    kwargs = {
        "network_name": "ieee13",
        "num_meters": 1,
        "seed": 0,
        "v_min": 0.95,
        "v_max": 1.05,
        "i_limit": 300.0,
        "episode_length": 4,
        "feeder_base_load_scale": 0.2,
        "meter_to_bus": [0],
        "distribution_derivative": "implicit",
    }
    kwargs[field] = value

    with pytest.raises(error_type):
        DistributionNetwork.create(**kwargs)


def test_distribution_meter_placement_requires_both_delta_phases() -> None:
    options = dict(
        network_name="ieee13", num_meters=2, seed=24,
        v_min=0.95, v_max=1.05, i_limit=300.0, episode_length=4,
        feeder_base_load_scale=0.15, distribution_derivative="implicit",
    )
    # Bus 646 has B/C but no A: BC (7) is valid; CA (8) is not.
    with pytest.raises(ValueError, match="Invalid net_index=8"):
        DistributionNetwork.create(**options, meter_to_bus=[7, 8])

    # Wye bus 652 has only A; its slot 27 must not require phase B.
    explicit = DistributionNetwork.create(**options, meter_to_bus=[7, 27])
    np.testing.assert_array_equal(explicit.meter_to_bus, [7, 27])
    sampled = DistributionNetwork.create(**options, meter_to_bus=[None, None])
    # This seed previously selected [10, 8] and failed even at 1 kW.
    assert 8 not in np.asarray(sampled.meter_to_bus)
    for network in (explicit, sampled):
        solved = jax.jit(network.step)(
            network.initial_state(),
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
        "episode_length": 4,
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
        episode_length=1,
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


def test_distribution_rejects_overwide_successful_measurement_domain() -> None:
    with pytest.raises(
        ValueError,
        match="Distribution voltage constraints and observations",
    ):
        _one_step_distribution_env(OverwideDistributionNetwork)


def test_distribution_bound_covers_simultaneous_under_and_over_voltage() -> None:
    with pytest.raises(
        ValueError,
        match="Distribution voltage constraints and observations",
    ):
        _one_step_distribution_env(
            DistributionNetwork,
            v_min=float(np.finfo(np.float32).tiny),
            v_max=float(np.float32(1.8e-19)),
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
    assert not bool(
        time_step.constraints.global_applicability["voltage"]
    )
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
    ("field", "value", "error_type"),
    (
        ("transmission_max_iterations", True, TypeError),
        ("transmission_max_iterations", 2.5, TypeError),
        ("transmission_max_iterations", 0, ValueError),
        ("transmission_tolerance", True, TypeError),
        ("transmission_tolerance", "1e-5", TypeError),
        ("transmission_tolerance", float("nan"), ValueError),
        ("transmission_tolerance", 1.0e300, ValueError),
        ("transmission_tolerance", 0.0, ValueError),
    ),
)
def test_transmission_network_block_rejects_ambiguous_solver_values(
    field: str,
    value: object,
    error_type: type[Exception],
):
    kwargs = {
        "distribution_kwargs": {},
        "transmission_case": "case14",
        "transmission_connection_bus": 1,
        "transmission_max_iterations": 4,
        "transmission_power_scale": None,
        "transmission_v_min": 0.94,
        "transmission_v_max": 1.06,
        "transmission_line_mva_limit": None,
        "transmission_tolerance": 1e-5,
    }
    kwargs[field] = value

    with pytest.raises(error_type):
        TransmissionDistributionNetwork.create(**kwargs)


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    (
        ("transmission_power_scale", True, TypeError),
        ("transmission_power_scale", 0.0, ValueError),
        ("transmission_power_scale", float("inf"), ValueError),
        ("transmission_v_min", 0.0, ValueError),
        ("transmission_v_min", 1.06, ValueError),
        ("transmission_v_max", 0.94, ValueError),
        ("transmission_line_mva_limit", 0.0, ValueError),
        ("transmission_line_mva_limit", -1.0, ValueError),
        ("transmission_line_mva_limit", float("inf"), ValueError),
    ),
)
def test_transmission_network_block_rejects_invalid_physical_limits(
    field: str,
    value: object,
    error_type: type[Exception],
) -> None:
    kwargs = {
        "distribution_kwargs": {},
        "transmission_case": "case14",
        "transmission_connection_bus": 1,
        "transmission_max_iterations": 4,
        "transmission_power_scale": None,
        "transmission_v_min": 0.94,
        "transmission_v_max": 1.06,
        "transmission_line_mva_limit": None,
        "transmission_tolerance": 1e-5,
    }
    kwargs[field] = value

    with pytest.raises(error_type):
        TransmissionDistributionNetwork.create(**kwargs)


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
    network_step = network.step(
        network.initial_state(),
        jnp.asarray([p_kW], dtype=jnp.float32),  # float32 (A,)
        jnp.zeros((1,), dtype=jnp.float32),  # float32 (A,)
    )
    state, _ = env.reset(jax.random.PRNGKey(0), _episode_step(env.episode_provider, 0))
    actions = {agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32) for agent in env.agents}
    device_step = env.device_step(state, actions)
    metrics = aggregate_agent_metrics(env, state, device_step.buffers)
    output = env.constraints(state, actions, device_step, metrics, network_step, state)

    np.testing.assert_allclose(network_step.substation_p_kW, p_kW)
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
    network = LossyCopperNetwork(
        meter_to_bus=jnp.asarray([2, 4], dtype=jnp.int32)
    )
    result = jax.jit(network.step)(
        network.initial_state(),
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
    result = network.step(
        network.initial_state(),
        jnp.asarray([maximum, maximum], dtype=jnp.float32),
        jnp.zeros((2,), dtype=jnp.float32),
    )

    assert bool(jnp.isinf(result.substation_p_kW))
    assert not bool(result.status.converged)
    assert bool(jnp.isinf(result.status.residual))
    assert result.status.converged.dtype == jnp.bool_
    assert result.status.residual.dtype == jnp.float32
    assert result.status.iterations.dtype == jnp.int32

    with pytest.raises(ValueError, match="p_kW must be float32"):
        network.step(
            network.initial_state(),
            jnp.asarray([1, 2], dtype=jnp.int32),
            jnp.zeros((2,), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="q_kVAr must be float32"):
        network.step(
            network.initial_state(),
            jnp.zeros((2,), dtype=jnp.float32),
            jnp.zeros((3,), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="q_kVAr must be float32"):
        network.step(
            network.initial_state(),
            jnp.zeros((2,), dtype=jnp.float32),
            jnp.zeros((2,), dtype=jnp.int32),
        )


@pytest.mark.parametrize("network_name", ("ieee13", "eulv_reduced", "ieee123"))
def test_sparse_y_build_preserves_sensitivity_without_retaining_impedance(network_name):
    """Different legacy loaders must initialize correctly without retaining Znet."""
    options = dict(
        network_name=network_name, num_meters=1, seed=0,
        meter_to_bus=[None],
        v_min=0.95, v_max=1.05, i_limit=300.0, episode_length=4,
        feeder_base_load_scale=0.2, distribution_derivative="implicit",
    )
    explicit = DistributionNetwork.create(**options)
    implicit = DistributionNetwork.create(**options, distribution_power_flow="implicit_zbus")
    assert explicit.feeder.pf_model.Z_jax is not None
    assert implicit.feeder.pf_model.Z_jax is None
    assert not hasattr(implicit.feeder.pf_model, "Z")
    assert not hasattr(implicit.feeder.pf_model, "Znet")
    np.testing.assert_array_equal(
        explicit.feeder.agent_voltage_sensitivity, implicit.feeder.agent_voltage_sensitivity,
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
            episode_length=4,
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
        episode_length=4,
        feeder_base_load_scale=0.2,
        meter_to_bus=[0],
        distribution_derivative="unrolled",
    )
    result = network.step(
        network.initial_state(),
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
        failed_step = implicit_network.step(
            implicit_network.initial_state(),
            jnp.reshape(active_power_kW, (1,)).astype(jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
        return failed_step.substation_p_kW

    failed_gradient = jax.grad(failed_slack_power)(jnp.float32(1.0e5))
    assert bool(jnp.isnan(failed_gradient))


def test_new_network_block_requires_no_new_environment_class():
    network = LossyCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )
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
        distributions=(CounterDistributionNetwork(
            meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
        ),),
        agent_indices=(jnp.asarray([0], dtype=jnp.int32),),
        demand_indices=(jnp.zeros((0,), dtype=jnp.int32),),
        feeder_groups=((0,),),
        feeder_names=("counter",),
        transmission=FixedTransmissionCore(
            p_inj_base=jnp.ones((2,), dtype=jnp.float32),
            branch_from=jnp.asarray([0], dtype=jnp.int32),
        ),
        transmission_max_iterations=2,
        transmission_tolerance=1.0e-5,
    )
    meter_p = jnp.asarray([1.0], dtype=jnp.float32)
    meter_q = jnp.asarray([0.0], dtype=jnp.float32)

    eager = network.step(network.initial_state(), meter_p, meter_q)
    compiled = jax.jit(network.step)(eager.state, meter_p, meter_q)

    def scan_step(state, _):
        result = network.step(state, meter_p, meter_q)
        return result.state, result.state.distribution[0].count

    final_state, counts = jax.lax.scan(
        scan_step,
        network.initial_state(),
        xs=None,
        length=4,
    )

    assert int(eager.state.distribution[0].count) == 1
    assert int(compiled.state.distribution[0].count) == 2
    np.testing.assert_array_equal(counts, np.asarray([1, 2, 3, 4]))
    assert int(final_state.distribution[0].count) == 4


def test_custom_copper_network_block_uses_task_defined_substation_plot(
    tmp_path,
    monkeypatch,
) -> None:
    network = LossyCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )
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
    assert "Substation Power (kW)" in {
        axis.get_ylabel() for axis in plt.gcf().axes
    }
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
        episode_length=24,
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

    monkeypatch.setattr(FixedMeasurementDistributionNetwork, "step", forbidden_step)

    trace = build_network_trace(env, rollout)

    np.testing.assert_allclose(trace.device_voltages, 0.99)
    np.testing.assert_allclose(trace.line_currents, 7.0)


def test_failed_solver_reports_failure_and_applies_only_explicit_penalty():
    network = FailedCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )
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
    assert (
        "network_failure"
        not in time_step.constraints.normalised_global_violations
    )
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


def test_hems_rejects_normalised_substation_overflow_before_tracing():
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "generator",
                    "p_min": 0.0,
                    "p_max": float(np.float32(1.0e38)),
                    "ramp_up": 1.0,
                    "ramp_down": 1.0,
                    "cost_coeff_linear": 0.0,
                    "cost_coeff_quad": 0.0,
                    "device_safe_clipping": False,
                }
            ],
        }
    ]

    with pytest.raises(
        ValueError,
        match="normalised HEMS substation constraint",
    ):
        HEMS(
            agent_configs=configs,
            hours=1,
            dt=1.0,
            environment_parameters=HEMSParameters(
                capacity_scale=1.0,
                substation_import_limit=0.0,
                substation_export_limit=0.0,
            ),
            episode_provider=_provider_for(configs, episode_length=1),
        )


def test_nonfinite_copper_input_is_reported_without_coercion():
    network = LossyCopperNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )
    result = network.step(
        network.initial_state(),
        jnp.asarray([jnp.nan], dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.float32),
    )

    assert not bool(result.status.converged)
    assert not bool(jnp.isfinite(result.substation_p_kW))
