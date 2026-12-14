"""Animation accepts custom traces and does not hide invalid network solves."""

from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from sageflex.viz_tools import AnimationTopology, animate_rollout
from sageflex.evaluation.rollouts import RolloutTrace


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
    with Image.open(destination) as image:
        assert image.n_frames == 3
        from matplotlib.colors import to_rgb
        curve_color = np.round(np.asarray(to_rgb(animation._fig.axes[1].lines[0].get_color())) * 255).astype(int)
        assert np.any(np.all(np.asarray(image.getpalette()).reshape(-1, 3) == curve_color, axis=1))
    assert animation._fig.axes[0].texts[0].get_text() == "a"
    history_axis = animation._fig.axes[1]
    limits = history_axis.get_xlim(), history_axis.get_ylim()
    animation._func(0)
    first_edge = history_axis.lines[0].get_clip_box().x1
    animation._func(2)
    assert history_axis.lines[0].get_clip_box().x1 > first_edge
    assert (history_axis.get_xlim(), history_axis.get_ylim()) == limits
    plt.close(animation._fig)




def test_optional_device_history_uses_fixed_panels_and_physical_aggregates():
    env, trace = custom_trace()
    env.device_types_list = ("battery", "battery", "heat_pump", "heat_pump", "gen", "solar")
    env.device_to_agent = np.array([0, 1, 0, 1, 0, 1])
    env.capacity_list = np.array([10., 30., 0., 0., 0., 0.])
    trace.telemetry.update({
        "soc_kWh": np.tile([5., 6., 0., 0., 0., 0.], (3, 1)),
        "indoor_temp_degC": np.tile([0., 0., 18., 22., 0., 0.], (3, 1)),
        "device_net_load_kW": np.tile([0., 0., 0., 0., -4., -7.], (3, 1)),
    })
    default = animate_rollout(env, trace, show=False)
    assert not any(axis.get_title() == "Aggregate battery SOC" for axis in default._fig.axes)
    detailed = animate_rollout(env, trace, show=False, show_device_history=True)
    panels = detailed._fig.axes[-3:]
    for axis, expected in zip(panels, (27.5, 20., 4.), strict=True):
        np.testing.assert_allclose(axis.lines[0].get_ydata(), expected)
    # No known devices: preserve three empty slots, not a variable-width row.
    empty_env, empty_trace = custom_trace()
    empty = animate_rollout(empty_env, empty_trace, show=False, show_device_history=True)
    assert len(empty._fig.axes) == len(default._fig.axes) + 3
    assert all(not axis.lines for axis in empty._fig.axes[-3:])
    for animation in (default, detailed, empty):
        animation._draw_was_started = True
        plt.close(animation._fig)


def test_failed_transmission_voltage_is_not_drawn(tmp_path):
    env, trace = custom_trace()
    trace.telemetry.update({
        "transmission_constraint_voltage_min_pu": np.array([1., 50., 1.]),
        "transmission_constraint_voltage_max_pu": np.array([1.02, 100., 1.02]),
        "transmission_solver_converged": np.array([True, False, True]),
        "network_solver_converged": np.array([True, False, True]),
    })
    animation = animate_rollout(env, trace, save_path=tmp_path / "failed.gif", show=False, dpi=40)
    voltage_axis = animation._fig.axes[3]
    assert voltage_axis.get_ylim()[1] < 2.0
    plt.close(animation._fig)
