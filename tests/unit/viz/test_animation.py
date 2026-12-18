"""Animation accepts custom traces and does not hide invalid network solves."""

from itertools import pairwise
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from sageflex.evaluation.rollouts import RolloutTrace
from sageflex.viz_tools import AnimationTopology, animate_rollout


def test_static_network_uses_configured_meters_without_data_or_power_flow(monkeypatch):
    from dataclasses import replace

    import sageflex
    from sageflex.algorithms.mappo import TrainingConfig
    from sageflex.envs import DistNetEnv, TransDistNetEnv
    from sageflex.networks import DistributionNetwork
    from sageflex.networks.feeder_config import DistributionFeeder

    def unexpected_solve(*args, **kwargs):
        raise AssertionError("Drawing a network must not require a power flow")

    monkeypatch.setattr(DistributionNetwork, "solve_pf", unexpected_solve)
    config = TrainingConfig(
        environment=DistNetEnv, network_name="ieee13", hidden_dims=(32,),
        agent_configs=[
            {"agent_name": name, "devices": [{"net_index": index}]}
            for name, index in (("A", 0), ("B", 33))
        ],
    )
    feeders = (DistributionFeeder("east", ("B",), 10), DistributionFeeder("west", ("A",), 9))
    coupled = replace(config, environment=TransDistNetEnv, environment_options={"distribution_feeders": feeders})
    for settings, expected in ((config, {"PCC"}), (coupled, {"Slack", "9", "10"})):
        ax = sageflex.plot_network(settings)
        assert {"A: 632", "B: 675"} | expected <= {text.get_text() for text in ax.texts}
        plt.close(ax.figure)


def custom_trace():
    env = SimpleNamespace(agents=("a", "b"), dt=0.25)
    constraints = SimpleNamespace(
        normalised_global_violations={"limit": np.array([0.2, 0.0, 0.1])},
        normalised_agent_violations={},
    )
    trace = RolloutTrace(
        0, {"a": np.zeros((3, 1)), "b": np.zeros((3, 1))}, None,
        SimpleNamespace(rewards={"a": np.array([1., 2., 3.]), "b": np.array([-1., 0., 1.])},
                        constraints=constraints), {},
    )
    return env, trace


def test_custom_environment_animation_without_grid_telemetry(tmp_path):
    env, trace = custom_trace()
    topology = AnimationTopology(np.array([[0, 0], [1, 1]]), ((0, 1),), (0, 1), ("a", "b"))
    destination = tmp_path / "custom.gif"
    animation = animate_rollout(env, trace, topology=topology, save_path=destination, show=False, dpi=40)
    curve = next(line for line in animation._fig.axes[1].lines if line.get_label() == "Total reward")
    np.testing.assert_allclose(curve.get_ydata(), [0., 2., 4.])
    with Image.open(destination) as image:
        assert image.n_frames == 3
        from matplotlib.colors import to_rgb
        curve_color = np.round(np.asarray(to_rgb(curve.get_color())) * 255).astype(int)
        assert np.any(np.all(np.asarray(image.getpalette()).reshape(-1, 3) == curve_color, axis=1))
    assert animation._fig.axes[0].texts[0].get_text() == "a"
    history_axis = curve.axes
    limits = history_axis.get_xlim(), history_axis.get_ylim()
    animation._func(0)
    first_edge = curve.get_clip_box().x1
    animation._func(2)
    assert curve.get_clip_box().x1 > first_edge
    assert (history_axis.get_xlim(), history_axis.get_ylim()) == limits
    plt.close(animation._fig)


def test_custom_topology_selects_only_recorded_device_histories():
    env, trace = custom_trace()
    env.device_types_list = ("battery", "battery", "heat_pump", "heat_pump", "gen", "solar")
    env.device_to_agent = np.array([0, 1, 0, 1, 0, 1])
    env.capacity_list = np.array([10., 30., 0., 0., 0., 0.])
    trace.telemetry.update({
        "soc_kWh": np.tile([5., 6., 0., 0., 0., 0.], (3, 1)),
        "indoor_temp_degC": np.tile([0., 0., 18., 22., 0., 0.], (3, 1)),
        "device_net_load_kW": np.tile([0., 0., 0., 0., -4., -7.], (3, 1)),
    })
    movie = animate_rollout(env, trace, show=False)
    # The agent reward scale must not include the solar device's -7 kW.
    scale = {text.get_text() for text in movie._fig.axes[0].texts}
    assert {"Agent reward", "-3", "3"} <= scale
    assert "-7" not in scale
    lines = {line.get_label(): line for ax in movie._fig.axes for line in ax.lines}
    for label, expected in [
        ("Mean battery SOC", 27.5), ("Mean indoor temperature", 20.),
        ("Total heat pump power", 0.), ("Total generator output", 4.),
    ]:
        np.testing.assert_allclose(lines[label].get_ydata(), expected)
    del trace.telemetry["indoor_temp_degC"]
    partial = animate_rollout(env, trace, show=False)
    labels = {text.get_text() for text in partial._fig.axes[0].texts}
    assert "Mean indoor temperature" not in labels
    assert "Total heat pump power" in labels
    empty = animate_rollout(*custom_trace(), show=False)
    assert len(empty._fig.axes) == 3  # Topology, total reward and violation.
    assert len(partial._fig.axes) == len(movie._fig.axes) - 1 == len(empty._fig.axes) + 3
    for animation in (movie, partial, empty):
        animation._draw_was_started = True
        plt.close(animation._fig)


def test_custom_constraints_expand_the_history_column():
    env, trace = custom_trace()
    trace.time_steps.constraints.normalised_global_violations = {
        f"limit_{i}": np.array([0., i, 0.]) for i in range(12)
    }
    animation = animate_rollout(env, trace, show=False)
    animation._fig.canvas.draw()
    panels = animation._fig.axes[1:]
    assert len(panels) == 13
    assert all(axis.get_position().height > 0 for axis in panels)
    assert all(a.get_position().y0 > b.get_position().y1 for a, b in pairwise(panels))
    plt.close(animation._fig)


def test_failed_transmission_voltage_is_not_drawn(tmp_path):
    env, trace = custom_trace()
    trace.telemetry.update({
        "transmission_constraint_voltage_min_pu": np.array([1., 50., 1.]),
        "transmission_constraint_voltage_max_pu": np.array([1.02, 100., 1.02]),
        "transmission_solver_converged": np.array([True, False, True]),
    })
    animation = animate_rollout(env, trace, save_path=tmp_path / "failed.gif", show=False, dpi=40)
    animation._func(1)
    assert "SOLVER FAILED" in {text.get_text() for text in animation._fig.axes[0].texts}
    curves = [
        line for axis in animation._fig.axes for line in axis.lines
        if line.get_label() == "Node voltage range (Tx)"
    ]
    assert len(curves) == 2
    for curve in curves:
        assert curve.axes.get_ylim()[1] < 2.0
        np.testing.assert_array_equal(np.isnan(curve.get_ydata()), [False, True, False])
    plt.close(animation._fig)


def test_hems_dispatch_preserves_totals_and_state_timing(tmp_path):
    from sageflex.networks.copper_plate import CopperPlateNetwork

    env, trace = custom_trace()
    env.network = CopperPlateNetwork.create(
        num_meters=2, substation_import_limit_kW=10.0, substation_export_limit_kW=8.0
    )
    env.device_types_list = ("battery", "heat_pump", "gen") * 2
    env.device_to_agent = np.array([0, 0, 0, 1, 1, 1])
    env.capacity_list = np.array([10., 0., 0., 30., 0., 0.])
    trace.telemetry.update({
        "soc_kWh": np.tile([5., 0., 0., 6., 0., 0.], (3, 1)),
        "indoor_temp_degC": np.tile([0., 18., 0., 0., 22., 0.], (3, 1)),
        "device_net_load_kW": np.tile([0., 3., -1., 0., 2., -3.], (3, 1)),
        "agent_net_load_kW": np.tile([2., -1.], (3, 1)),
        "substation_power_kW": np.ones(3),
        "import_price_GBP_per_kWh": np.tile([.12, .24], (3, 1)),
        "export_price_GBP_per_kWh": np.full((3, 2), .06),
    })
    movie = animate_rollout(env, trace, show=False,
                            save_path=tmp_path / "homes.gif", dpi=50, frame_stride=2)
    with Image.open(tmp_path / "homes.gif") as gif:
        assert gif.n_frames == 2
    lines = {line.get_label(): line for ax in movie._fig.axes for line in ax.lines}
    for label, expected in [
        ("Total PCC power", 1.), ("Mean battery SOC", 27.5), ("Total heat pump power", 5.),
        ("Mean indoor temperature", 20.), ("Total generator output", 4.),
    ]:
        np.testing.assert_allclose(lines[label].get_ydata(), expected)
    np.testing.assert_allclose(lines["Mean battery SOC"].get_xdata(), [.25, .5, .75])
    np.testing.assert_allclose(lines["Total PCC power"].get_xdata(), [0, .25, .5])
    assert "Mean tariff (p/kWh)" in [t.get_text() for t in movie._fig.axes[0].texts]
    plt.close(movie._fig)

    # HEMS records unit-voltage placeholders even with a custom drawing.
    for bound in ("min", "max"):
        for phase in "ABC":
            trace.telemetry[f"v_{bound}_{phase}_pu"] = np.ones(3)
    shared = AnimationTopology(np.array([[0, 0]]), (), (0, 0), ("PCC",))
    custom = animate_rollout(env, trace, topology=shared, show=False)
    labels = {text.get_text() for text in custom._fig.axes[0].texts}
    assert {"PCC", "Total net power", "Mean battery SOC"} <= labels
    assert "Node voltage range" not in labels
    custom._draw_was_started = True
    plt.close(custom._fig)
