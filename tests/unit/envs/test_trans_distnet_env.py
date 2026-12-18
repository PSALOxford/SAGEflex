import numpy as np
import pytest
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from flax import struct

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.data.profile_schema import resolve_profile_plan
from sageflex.data.assignments import build_profile_requirements
from sageflex.networks.transmission import TransmissionNetwork
from sageflex.envs import build_environment
from sageflex.networks import (
    SolverStatus,
    TransmissionDistributionNetwork,
)
from sageflex.networks.profiles import (
    distribution_profile_requirement,
    transmission_profile_requirement,
)
from sageflex.envs.trans_distnet_env import EnvironmentParameters, TransDistNetEnv
from sageflex.evaluation.rollouts import collect_rollout
from sageflex.viz_tools.rollout_plots import plot_rollout


NETWORK_REQUIREMENTS = (
    distribution_profile_requirement("ieee13"),
    transmission_profile_requirement("case14", 10),
)


def _battery_cfg():
    return {
        "type": "battery",
        "device_name": "battery_main",
        "capacity": 10.0,
        "end_soc_target": 5.0,
        "max_power": 5.0,
    }


def _home_devices():
    return [
        _battery_cfg(),
        {"type": "demand", "device_name": "demand_main", "peak_power_kW": 4.0},
        {"type": "solar", "device_name": "solar_main", "peak_power_kW": 3.0},
    ]


class _DummyEpisodeProvider(BaseEpisodeProvider):
    def __init__(self):
        super().__init__()
        self.num_parallel_envs = 1
        self.num_agents = 1
        self.num_devices = 3
        self.episode_length = 1
        self.passive_net_max_abs_by_agent = np.asarray([4.0], dtype=np.float32)
        self.tariff_max_abs_by_agent = np.asarray([0.5], dtype=np.float32)
        self.agent_signature = ("home_0",)
        self.device_signature = (
            ("home_0", "battery_main", "battery", 1.0),
            ("home_0", "demand_main", "demand", 4.0),
            ("home_0", "solar_main", "solar", 3.0),
        )
        self.agent_layout = {
            "source_indices": np.asarray([0], dtype=np.int32),
            "source_ids": ("home_0",),
        }
        self.device_layouts = {
            "demand": {
                "device_indices": np.asarray([1], dtype=np.int32),
                "source_indices": np.asarray([0], dtype=np.int32),
                "profile_scales": np.asarray([4.0], dtype=np.float32),
                "source_ids": ("demand_0",),
            },
            "solar": {
                "device_indices": np.asarray([2], dtype=np.int32),
                "source_indices": np.asarray([0], dtype=np.int32),
                "profile_scales": np.asarray([3.0], dtype=np.float32),
                "source_ids": ("solar_0",),
            },
        }
        profile_requirements = (
            *build_profile_requirements(
                [{"agent_name": "home_0", "devices": _home_devices()}]
            ),
            *NETWORK_REQUIREMENTS,
        )
        source_ids_by_group = {
            "agent": self.agent_layout["source_ids"],
            **{
                group_name: layout["source_ids"]
                for group_name, layout in self.device_layouts.items()
            },
        }
        network_batches = {}
        for requirement in NETWORK_REQUIREMENTS:
            group_name = requirement.schema.group
            num_sources = len(requirement.targets)
            source_ids_by_group[group_name] = tuple(
                f"{group_name}_{index}" for index in range(num_sources)
            )
            network_batches[group_name] = {
                signal.name: jnp.ones((1, num_sources, 1), dtype=jnp.float32)
                for signal in requirement.schema.signals
            }
        self.profile_plan = resolve_profile_plan(
            profile_requirements,
            source_ids_by_group=source_ids_by_group,
            assignment_by_group={
                requirement.schema.group: "unique"
                for requirement in profile_requirements
            },
            assignment_seed=0,
        )
        # Batch leaves are float32 (B, P_type, T).
        self._batch = {
            "agent": {
                "import_price": jnp.array([[[0.5]]], dtype=jnp.float32),
                "export_price": jnp.array([[[0.25]]], dtype=jnp.float32),
            },
            "demand": {
                "demand": jnp.array([[[1.0]]], dtype=jnp.float32),
            },
            "solar": {
                "solar": jnp.array([[[0.0]]], dtype=jnp.float32),
            },
            **network_batches,
        }

    def __iter__(self):
        return self

    def __next__(self):
        return self._batch

    def get_split_episode_count(self, split: str = "train") -> int:
        self._validate_split(split)
        return 1

    def get_normalization_stats(self, split: str | None = None):
        del split
        agent_zeros = jnp.zeros((1,), dtype=jnp.float32)
        agent_ones = jnp.ones((1,), dtype=jnp.float32)
        outdoor = jnp.empty((0,), dtype=jnp.float32)
        return {
            "import_price_min": agent_zeros,
            "import_price_max": agent_ones,
            "export_price_min": agent_zeros,
            "export_price_max": agent_ones,
            "net_demand_min": agent_zeros,
            "net_demand_max": agent_ones,
            "outdoor_temp_min": outdoor,
            "outdoor_temp_max": outdoor,
        }

    def get_episode_profiles(self, split_index: int, split: str = "test"):
        self._validate_split(split)
        if split_index != 0:
            raise IndexError(split_index)
        return {
            device_type: {
                signal_name: values[0] for signal_name, values in type_batch.items()
            }
            for device_type, type_batch in self._batch.items()
        }

    def episode_step(self) -> dict[str, dict[str, jax.Array]]:
        return {
            device_type: {
                signal_name: values[0, :, 0]
                for signal_name, values in type_batch.items()
            }
            for device_type, type_batch in self._batch.items()
        }


def _env(
    *,
    capacity_scale: float | None = 1.0,
    transmission_line_mva_limit: float | None = None,
    transmission_v_min: float = 0.94,
    transmission_v_max: float = 1.06,
    distribution_v_min: float = 0.95,
    distribution_v_max: float = 1.05,
    solver_failure_penalty: float = 0.0,
    **kwargs,
):
    return TransDistNetEnv(
        agent_configs=[{"agent_name": "home_0", "devices": _home_devices()}],
        hours=1,
        dt=1.0,
        data_split="test",
        environment_parameters=EnvironmentParameters(
            capacity_scale=capacity_scale,
            v_min=distribution_v_min,
            v_max=distribution_v_max,
            transmission_line_mva_limit=transmission_line_mva_limit,
            transmission_v_min=transmission_v_min,
            transmission_v_max=transmission_v_max,
            solver_failure_penalty=solver_failure_penalty,
        ),
        episode_provider=_DummyEpisodeProvider(),
        **kwargs,
    )


def test_auto_capacity_scale_is_resolved_before_coupled_device_build():
    env = _env(capacity_scale=None)
    assert env.environment_parameters.capacity_scale is not None


@struct.dataclass
class _ForcedStatusTransDistNetwork(TransmissionDistributionNetwork):
    """Test network that changes status only after running the real solvers."""

    distribution_converged: bool = struct.field(pytree_node=False, default=True)
    transmission_converged: bool = struct.field(pytree_node=False, default=True)
    nonfinite_transmission: bool = struct.field(pytree_node=False, default=False)

    def solve_pf(
        self,
        p_kW,
        q_kVAr,
        *,
        solver_state=None,
        fixed_demand_scale=None,
        transmission_demand_scale=None,
    ):
        result = super().solve_pf(
            p_kW,
            q_kVAr,
            solver_state=solver_state,
            fixed_demand_scale=fixed_demand_scale,
            transmission_demand_scale=transmission_demand_scale,
        )
        distribution_status = SolverStatus(
            converged=jnp.asarray(self.distribution_converged, dtype=jnp.bool_),
            residual=jnp.asarray(
                0.0 if self.distribution_converged else 2.0,
                dtype=jnp.float32,
            ),
            iterations=result.measurements.distribution_status.iterations,
        )
        transmission_residual = (
            jnp.inf
            if self.nonfinite_transmission
            else (0.0 if self.transmission_converged else 3.0)
        )
        transmission_status = SolverStatus(
            converged=jnp.asarray(self.transmission_converged, dtype=jnp.bool_),
            residual=jnp.asarray(transmission_residual, dtype=jnp.float32),
            iterations=result.measurements.transmission_status.iterations,
        )
        transmission = result.measurements.transmission
        if self.nonfinite_transmission:
            transmission = transmission.replace(
                bus_voltage_pu=jnp.full_like(transmission.bus_voltage_pu, jnp.nan),
                bus_angle_rad=jnp.full_like(transmission.bus_angle_rad, jnp.nan),
                line_flow_MVA=jnp.full_like(transmission.line_flow_MVA, jnp.nan),
            )
        overall_converged = jnp.logical_and(
            distribution_status.converged,
            transmission_status.converged,
        )
        overall_status = SolverStatus(
            converged=overall_converged,
            residual=jnp.maximum(
                distribution_status.residual,
                transmission_status.residual,
            ),
            iterations=(
                distribution_status.iterations + transmission_status.iterations
            ),
        )
        return result.replace(
            status=overall_status,
            measurements=result.measurements.replace(
                distribution_status=distribution_status,
                transmission_status=transmission_status,
                transmission=transmission,
            ),
        )


def _force_solver_status(
    env: TransDistNetEnv,
    *,
    distribution_converged: bool,
    transmission_converged: bool,
    nonfinite_transmission: bool = False,
) -> None:
    network = env.network
    assert isinstance(network, TransmissionDistributionNetwork)
    env.network = _ForcedStatusTransDistNetwork(
        distributions=network.distributions,
        meter_indices=network.meter_indices,
        demand_indices=network.demand_indices,
        feeder_names=network.feeder_names,
        feeder_groups=network.feeder_groups,
        transmission=network.transmission,
        transmission_max_iterations=network.transmission_max_iterations,
        transmission_tolerance=network.transmission_tolerance,
        distribution_converged=distribution_converged,
        transmission_converged=transmission_converged,
        nonfinite_transmission=nonfinite_transmission,
    )


def test_trans_distnet_env_step_exposes_hierarchical_constraint_keys():
    env = _env()
    network = env.network
    assert isinstance(network, TransmissionDistributionNetwork)
    assert env.episode_length == 1
    episode_step = env.episode_provider.episode_step()
    episode_step["transmission_demand"]["demand"] = jnp.full(
        network.transmission.fixed_demand_indices.shape,
        0.4,
        dtype=jnp.float32,
    )
    state, reset_time_step = env.reset(jax.random.PRNGKey(0), episode_step)
    actions = {"home_0": jnp.zeros(env.action_space("home_0").shape, dtype=jnp.float32)}
    devices = env.device_step(state, jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    device_p = devices.buffers.net_load_contributions
    expected_pf = network.solve_pf(
        env.mapping.sum_device_values_to_agents(device_p),
        env.mapping.sum_device_values_to_agents(env.device_q_over_p * device_p),
        fixed_demand_scale=state.profile_values["distribution_demand"]["demand"],
        transmission_demand_scale=state.profile_values["transmission_demand"]["demand"],
    )
    state, time_step, telemetry = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        actions,
        episode_step,
    )

    assert set(reset_time_step.observations) == {"home_0"}
    assert set(time_step.observations) == {"home_0"}
    assert state.profile_values["demand"]["demand"].shape == (1,)
    assert state.profile_values["demand"]["demand"].dtype == jnp.float32
    state_fields = set(state.__dataclass_fields__)
    assert "episode_batch_idx" not in state_fields
    assert not any(field_name.endswith("_ts") for field_name in state_fields)
    assert set(time_step.rewards) == {"home_0"}
    assert time_step.rewards["home_0"].shape == ()
    assert time_step.rewards["home_0"].dtype == jnp.float32
    np.testing.assert_allclose(
        time_step.rewards["home_0"],
        -time_step.costs.normalised_agent[0] / 1000.0,
        rtol=1e-6,
    )
    assert bool(time_step.truncated)
    assert set(time_step.constraints.normalised_global_violations) == {
        "distribution_voltage",
        "transmission_voltage",
        "transmission_lineflow",
    }
    assert env.global_constraint_raw_names == {
        "distribution_voltage": "distribution_voltage_pu",
        "transmission_voltage": "transmission_voltage_pu",
        "transmission_lineflow": "transmission_lineflow_mva",
    }
    original_global = time_step.constraints.raw_global_violations
    assert "distribution_voltage_pu" in original_global
    assert "transmission_voltage_pu" in original_global
    assert "transmission_lineflow_mva" in original_global
    assert float(original_global["transmission_lineflow_mva"]) == pytest.approx(0.0)
    assert set(original_global) == set(env.global_constraint_raw_names.values())
    assert float(telemetry["transmission_lineflow_actual_MVA"]) > 0.0
    np.testing.assert_allclose(
        telemetry["transmission_lineflow_actual_MVA"],
        jnp.max(expected_pf.measurements.transmission.line_flow_MVA),
        rtol=1e-6,
    )
    assert telemetry["distribution_slack_p_kW"].shape == ()
    assert telemetry["transmission_constraint_voltage_min_pu"].shape == ()
    assert telemetry["transmission_constraint_voltage_max_pu"].shape == ()
    np.testing.assert_allclose(
        np.asarray(time_step.costs.raw_agent),
        np.asarray([2.0], dtype=np.float32),
    )
    constraints = time_step.constraints
    distribution_den = (
        (network.distribution.feeder.v_max - network.distribution.feeder.v_min)
        / 2.0
        * env.episode_length
    )
    transmission_den = (
        (network.transmission.v_max - network.transmission.v_min)
        / 2.0
        * env.episode_length
    )
    np.testing.assert_allclose(
        constraints.normalised_global_margins["distribution_voltage"],
        constraints.raw_global_margins["distribution_voltage_pu"] / distribution_den,
    )
    np.testing.assert_allclose(
        constraints.normalised_global_margins["transmission_voltage"],
        constraints.raw_global_margins["transmission_voltage_pu"] / transmission_den,
    )


@pytest.mark.parametrize(
    (
        "distribution_converged",
        "transmission_converged",
        "expected_distribution_applicable",
        "expected_transmission_applicable",
        "expected_residual",
    ),
    (
        (False, True, False, True, 2.0),
        (True, False, True, False, 3.0),
    ),
    ids=("distribution-only-failure", "transmission-only-failure"),
)
def test_partial_solver_failure_uses_overall_status_and_local_kpi_masks(
    distribution_converged: bool,
    transmission_converged: bool,
    expected_distribution_applicable: bool,
    expected_transmission_applicable: bool,
    expected_residual: float,
):
    env = _env(
        transmission_line_mva_limit=1_000.0,
        solver_failure_penalty=1.0,
    )
    _force_solver_status(
        env,
        distribution_converged=distribution_converged,
        transmission_converged=transmission_converged,
    )
    episode_step = env.episode_provider.episode_step()
    state, _ = env.reset(jax.random.PRNGKey(0), episode_step)
    _, time_step, telemetry = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.zeros((1,), dtype=jnp.float32)},
        episode_step,
    )

    constraints = time_step.constraints
    assert bool(time_step.terminated)
    assert "network_failure" not in constraints.normalised_global_violations
    assert (
        bool(constraints.global_applicability["distribution_voltage"])
        is expected_distribution_applicable
    )
    assert (
        bool(constraints.global_applicability["transmission_voltage"])
        is expected_transmission_applicable
    )
    assert (
        bool(constraints.global_applicability["transmission_lineflow"])
        is expected_transmission_applicable
    )
    assert float(time_step.costs.normalised_global_extra) == 1.0
    assert float(time_step.costs.raw_global_extra) == 0.0
    assert bool(jnp.isfinite(time_step.rewards["home_0"]))
    assert not bool(telemetry["network_solver_converged"])
    assert float(telemetry["network_solver_residual"]) == expected_residual
    assert (
        bool(telemetry["distribution_power_flow_converged"]) is distribution_converged
    )
    assert bool(telemetry["transmission_solver_converged"]) is transmission_converged


def test_nonfinite_transmission_result_keeps_declared_failure_penalty_finite():
    env = _env(
        transmission_line_mva_limit=1_000.0,
        solver_failure_penalty=1.0,
    )
    _force_solver_status(
        env,
        distribution_converged=True,
        transmission_converged=False,
        nonfinite_transmission=True,
    )
    episode_step = env.episode_provider.episode_step()
    state, _ = env.reset(jax.random.PRNGKey(0), episode_step)
    _, time_step, telemetry = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.zeros((1,), dtype=jnp.float32)},
        episode_step,
    )

    constraints = time_step.constraints
    assert bool(time_step.terminated)
    assert float(time_step.costs.normalised_global_extra) == 1.0
    assert bool(jnp.isfinite(time_step.rewards["home_0"]))
    assert "network_failure" not in constraints.normalised_global_violations
    assert not bool(constraints.global_applicability["transmission_voltage"])
    assert not bool(constraints.global_applicability["transmission_lineflow"])
    assert not bool(
        jnp.isfinite(constraints.raw_global_violations["transmission_voltage_pu"])
    )
    assert not bool(telemetry["network_solver_converged"])
    assert bool(jnp.isinf(telemetry["network_solver_residual"]))
    assert not bool(telemetry["transmission_solver_converged"])


def test_rollout_network_outputs_match_the_completed_transition():
    env = _env()
    episode_step = env.episode_provider.episode_step()
    state, _ = env.reset(jax.random.PRNGKey(0), episode_step)
    actions = {"home_0": jnp.zeros((1,), dtype=jnp.float32)}
    expected_state, _ = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        episode_step,
    )

    def action_function(_time_step, _state, key):
        return actions, key

    rollout = collect_rollout(
        env,
        action_function,
        jax.random.PRNGKey(0),
        episode_index=0,
    )

    assert rollout.telemetry["substation_power_kW"][0] == pytest.approx(
        float(expected_state.substation_p_kW)
    )
    assert rollout.telemetry["v_min_A_pu"][0] == pytest.approx(
        float(expected_state.v_min_A)
    )
    assert rollout.telemetry["v_max_A_pu"][0] == pytest.approx(
        float(expected_state.v_max_A)
    )
    assert rollout.telemetry["substation_power_kW"][0] != pytest.approx(
        float(state.substation_p_kW)
    )


def test_transmission_plot_uses_the_network_voltage_bounds(
    tmp_path,
    monkeypatch,
) -> None:
    env = _env(transmission_v_min=0.91, transmission_v_max=1.09)

    def action_function(_time_step, _state, key):
        return {"home_0": jnp.zeros((1,), dtype=jnp.float32)}, key

    rollout = collect_rollout(
        env,
        action_function,
        jax.random.PRNGKey(0),
        episode_index=0,
    )
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    plot_rollout(env, rollout, save_path=tmp_path / "transmission.png")

    voltage_axis = next(
        axis
        for axis in plt.gcf().axes
        if axis.get_title() == "Transmission PQ Voltage Constraint"
    )
    limits = {
        float(np.asarray(line.get_ydata()).flat[0]) for line in voltage_axis.lines
    }
    assert any(value == pytest.approx(0.91) for value in limits)
    assert any(value == pytest.approx(1.09) for value in limits)
    voltage_range = next(
        line for line in voltage_axis.lines if line.get_marker() == "o"
    )
    np.testing.assert_allclose(
        voltage_range.get_ydata(),
        [
            rollout.telemetry["transmission_constraint_voltage_min_pu"][0],
            rollout.telemetry["transmission_constraint_voltage_max_pu"][0],
        ],
    )


def test_policy_grid_telemetry_preserves_actions_and_environment_outputs():
    from flax import struct
    from types import SimpleNamespace
    from sageflex.algorithms.api import PolicyDiagnostics
    from sageflex.evaluation.rollouts import collect_policy_rollout

    @struct.dataclass
    class ZeroPolicy:
        diagnostic_names = ()

        def initial_state(self, batch_shape):
            return jnp.zeros(batch_shape)

        def prepare_episode(self, state, context):
            return state

        def reset(self, state, episode_start):
            return state

        def act_arrays(self, state, time_step, key, *, deterministic):
            return (
                jnp.zeros((1,), dtype=jnp.float32),
                state,
                PolicyDiagnostics(jnp.empty((1, 0))),
            )

    class EvaluationProvider(_DummyEpisodeProvider):
        def get_episode_metadata(self, index, split):
            return SimpleNamespace(source_block_id=index)

    env = _env()
    env.episode_provider = EvaluationProvider()
    plain, detailed = [
        collect_policy_rollout(
            env,
            ZeroPolicy(),
            evaluation_seed=19,
            episode_index=0,
            deterministic=True,
            include_grid_telemetry=include,
        )
        for include in (False, True)
    ]
    for first, second in zip(
        jax.tree.leaves((plain.actions, plain.states, plain.time_steps)),
        jax.tree.leaves((detailed.actions, detailed.states, detailed.time_steps)),
        strict=True,
    ):
        np.testing.assert_allclose(first, second, atol=2e-6, rtol=2e-6)
    assert detailed.telemetry["transmission_bus_voltage_pu"].shape == (1, 14)
    assert "distribution_line_current_A" in detailed.telemetry
    assert "transmission_line_flow_MVA" in detailed.telemetry
    from sageflex.viz_tools.grid import build_network_trace

    display = build_network_trace(env, detailed)
    num_transmission_lines = len(env.network.transmission.branch_from)
    assert np.all(np.isnan(display.line_loading_ratios[:, :num_transmission_lines]))
    assert np.all(np.isfinite(display.line_loading_ratios[:, num_transmission_lines:]))


def test_transmission_failure_keeps_distribution_power_in_plots(tmp_path):
    from unittest.mock import patch

    from sageflex.viz_tools.dispatch import plot_dispatch
    from sageflex.viz_tools.grid import animate_rollout_grid
    from sageflex.viz_tools.network_series import substation_power_series

    env = _env()
    _force_solver_status(
        env,
        distribution_converged=True,
        transmission_converged=False,
    )

    def zero_action(_time_step, _state, key):
        return {"home_0": jnp.zeros((1,), dtype=jnp.float32)}, key

    rollout = collect_rollout(
        env,
        zero_action,
        jax.random.PRNGKey(0),
        include_grid_telemetry=True,
    )
    expected_power = rollout.telemetry["substation_power_kW"].copy()
    assert not np.any(rollout.telemetry["network_solver_converged"])
    assert np.all(rollout.telemetry["distribution_power_flow_converged"])

    np.testing.assert_array_equal(substation_power_series(rollout.telemetry), expected_power)
    animation = animate_rollout_grid(env, rollout, show=False)
    try:
        animation._func(0)
        labels = [t.get_text() for t in animation._fig.axes[0].texts]
        assert "Node voltage range (Tx)" in labels
        assert "Node voltage range (Dx)" in labels
        assert "SOLVER FAILED" in labels
        assert "Substation power" not in labels
        assert "Total PCC power" not in labels
        assert "Peak line loading" in labels
        for layer, valid in (("Tx", False), ("Dx", True)):
            limits = [
                line.get_ydata() for axis in animation._fig.axes for line in axis.lines
                if line.get_label() == f"Node voltage range ({layer})"
            ]
            assert len(limits) == 2
            assert all(np.all(np.isfinite(curve) == valid) for curve in limits)
    finally:
        animation._draw_was_started = True
        plt.close(animation._fig)

    with patch("sageflex.viz_tools.dispatch.plt.close", wraps=plt.close) as close:
        plot_dispatch(
            env,
            rollout,
            save_path=tmp_path / "partial-failure.png",
            title="Feeder power",
        )
    grid_import = next(
        curve
        for curve in close.call_args.args[0].axes[0].patches
        if curve.get_label() == "grid import"
    )
    np.testing.assert_array_equal(grid_import.get_data().values, expected_power)
    np.testing.assert_array_equal(
        rollout.telemetry["substation_power_kW"], expected_power
    )
    for axis in plt.gcf().axes:
        for line in axis.lines:
            if len(line.get_xdata()) == 1:
                assert line.get_marker() == "o"
    plt.close(plt.gcf())


def test_transmission_connection_bus_must_have_existing_load():
    with pytest.raises(ValueError, match="no fixed load"):
        TransmissionNetwork.create(
            case_name="case14",
            connection_bus=7,
            distribution_base_p_mw=1.0,
        )


@pytest.mark.parametrize(
    ("case_name", "connection_bus"),
    (("case30", 10), ("case118", 103), ("case300", 319)),
)
def test_optional_transmission_cases_preserve_bus_ids_and_voltage_setpoints(
    case_name,
    connection_bus,
):
    pytest.importorskip("pypower")
    from sageflex.networks.transmission_nr_sparse import make_pv_connection_case

    case = make_pv_connection_case(case_name, connection_bus)
    bus_rows = {int(bus_id): row for row, bus_id in enumerate(case.bus[:, 0])}
    assert bus_rows[connection_bus] in case.pv_idx
    for generator in case.gen[case.gen[:, 7] > 0]:
        row = bus_rows[int(generator[0])]
        if case.bus[row, 1] in (2, 3):
            assert case.v_mag_init[row] == pytest.approx(generator[5])
    if case_name == "case300":
        assert bus_rows[319] == 230  # External IDs are not array offsets.


def test_transmission_connection_bus_id_is_converted_from_pq_to_pv():
    distribution_base_p_mw = 0.6588236165889044
    block = TransmissionNetwork.create(
        case_name="case14",
        connection_bus=10,
        distribution_base_p_mw=distribution_base_p_mw,
        line_mva_limit=1.0,
    )

    assert block.connection_bus == 10
    assert block.connection_bus_index == 9
    assert 9 in set(np.asarray(block.pv_idx))
    assert 9 not in set(np.asarray(block.pq_idx))
    assert 9 not in set(np.asarray(block.voltage_constraint_indices))
    assert set(np.asarray(block.voltage_constraint_indices)) == set(
        np.asarray(block.pq_idx)
    )
    assert block.fixed_load_mw == pytest.approx(9.0)
    assert block.distribution_power_scale == pytest.approx(9.0 / distribution_base_p_mw)

    solved = block.solve_pf()
    result = solved.measurements

    assert result.bus_voltage_pu.dtype == jnp.float32
    assert result.bus_voltage_pu.shape == block.p_inj_base.shape
    assert result.bus_angle_rad.dtype == jnp.float32
    assert result.bus_angle_rad.shape == block.p_inj_base.shape
    assert result.line_flow_MVA.dtype == jnp.float32
    assert result.line_flow_MVA.shape == block.branch_from.shape
    assert solved.status.residual.dtype == jnp.float32
    assert solved.status.iterations.dtype == jnp.int32
    assert int(solved.status.iterations) == 3
    assert bool(jnp.all(jnp.isfinite(result.bus_voltage_pu)))


def test_build_environment_can_select_trans_distnet_without_renaming_feeder():
    class Config:
        environment = TransDistNetEnv
        network_name = "ieee13"
        agent_configs = [{"agent_name": "home_0", "devices": _home_devices()}]
        action_type = "continuous"
        discrete_action_bins = 5
        hours = 1
        dt = 1.0
        episode_length = 1
        episode_provider = _DummyEpisodeProvider()
        environment_options = {}

    config = Config()
    env = build_environment(
        config,
        data_split="test",
        episode_provider=config.episode_provider,
    )

    assert isinstance(env, TransDistNetEnv)
    assert env.network_name == "ieee13"
    assert env.transmission_case == "case14"
