"""Focused selected-policy dispatch replay and plotting check."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from sageflex.evaluation import runs as dispatch_runner
from sageflex.evaluation.runs import _replayed_economic_cost
from sageflex.evaluation.runs import run_evaluation
from sageflex.evaluation.policy import evaluate_policy
from sageflex.api import build_experiment
from sageflex.algorithm_tools.training import run_training
from sageflex.algorithm_tools.configuration import load_config
from sageflex.viz_tools.dispatch import plot_dispatch
from sageflex.evaluation.rollouts import collect_policy_rollout, collect_rollout


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "tests/configs/hems/ippo_smoke_2node.py"


@pytest.mark.parametrize("battery_count", [1, 9])
def test_dispatch_shows_unclipped_soc_for_individuals_and_populations(
    tmp_path,
    battery_count,
):
    config = replace(
        load_config(CONFIG),
        action_type="continuous",
        profile_assignments=dict(
            assignment=dict(agents="shared", devices={}, network={}),
            assignment_seed=42,
        ),
        agent_configs=[
            dict(
                agent_name="home",
                devices=[
                    dict(
                        type="battery",
                        device_name=f"battery_{index}",
                        capacity=1.0,
                        max_power=8.0,
                        end_soc_target=0.5,
                        device_safe_clipping=False,
                    )
                    for index in range(battery_count)
                ],
            )
        ],
    )
    controls = jnp.asarray([1.0, -1.0, -1.0, 1.0], dtype=jnp.float32)

    def actions(time_step, state, key):
        return {"home": jnp.full((battery_count,), controls[state.t])}, key

    with build_experiment(config, purpose="evaluation", data_path=config.data_path) as runtime:
        env = runtime.environment
        rollout = collect_rollout(env, actions, jax.random.PRNGKey(7))
        soc_percent = 100.0 * rollout.telemetry["soc_kWh"]
        assert soc_percent.min() < 0.0 < 100.0 < soc_percent.max()

        with patch("sageflex.viz_tools.dispatch.plt.close", wraps=plt.close) as close:
            plot_dispatch(
                env, rollout, save_path=tmp_path / "dispatch.png", title="Unclipped SOC"
            )

    axis = next(
        ax for ax in close.call_args.args[0].axes if ax.get_ylabel() == "SOC (%)"
    )
    lower, upper = axis.get_ylim()
    assert lower < soc_percent.min()
    assert upper > soc_percent.max()
    limits = [
        line.get_ydata()[0] for line in axis.lines if line.get_linestyle() == "--"
    ]
    assert limits == [0.0, 100.0]


def test_dispatch_replays_a_later_evaluation_episode_and_plots(
    tmp_path: Path,
    create_verified_data_package,
):
    (tmp_path / "src" / "sageflex").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'sageflex-dispatch-test'\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "dispatch_config.py"
    (tmp_path / "fixed_load.py").write_text(
        (ROOT / "tests/configs/hems/fixed_load.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config_path.write_text(
        CONFIG.read_text(encoding="utf-8")
        + "\nfrom fixed_load import FIXED_LOAD_SPEC\n"
        "class CustomLoadHEMS(HEMS):\n"
        "    device_specs = (*HEMS.device_specs, FIXED_LOAD_SPEC)\n"
        "config['environment'] = CustomLoadHEMS\n"
        "config['data_path'] = 'profiles'\n"
        "config['agent_configs'][0]['devices'].append(\n"
        "    dict(type='fixed_load', device_name='always_on', power_kW=0.5)\n"
        ")\n"
        f"config['runs_directory'] = {str(tmp_path / 'runs')!r}\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    create_verified_data_package(
        tmp_path / "data" / "profiles",
        config=config,
        episode_hours=1,
    )
    with build_experiment(
        config,
        purpose="evaluation", data_path=config.data_path,
        config_path=config_path,
    ) as runtime:
        learner = runtime.algorithm_definition.build_learner(
            config, runtime.environment
        )
        policy = learner.build_policy(learner.initialize(jax.random.PRNGKey(5)))

        def scenarios():
            iterator = runtime.episode_provider.batches(
                split="test",
                batch_size=1,
                seed=0,
                shuffle=False,
                repeat=False,
            )
            try:
                yield from iterator
            finally:
                iterator.close()

        evaluation = evaluate_policy(
            runtime.environment,
            policy,
            scenarios,
            evaluation_seeds=(19,),
            primal_dual=config.primal_dual,
            constraint_penalties=config.constraint_penalties,
        )
        initial_episode = next(scenarios())
        initial_state, _ = runtime.environment.reset(
            jax.random.PRNGKey(1),
            jax.tree.map(lambda rows: rows[0, :, 0], initial_episode.profiles),
        )
        initial_arrays = tuple(
            getattr(initial_state, field)
            for field in runtime.environment.physical_state_fields
        )
        explicit_start = dict(
            evaluation_seeds=(19,),
            initial_state_arrays=initial_arrays,
            primal_dual=config.primal_dual,
            constraint_penalties=config.constraint_penalties,
        )
        unbatched = evaluate_policy(
            runtime.environment, policy, scenarios, batch_size=1, **explicit_start
        )
        grouped = evaluate_policy(
            runtime.environment, policy, scenarios, batch_size=2, **explicit_start
        )
        assert unbatched.per_seed[0].episodes == grouped.per_seed[0].episodes
        # One battery and heat pump are checked once at each episode's end,
        # not once per timestep as with their ordinary operating limits.
        for constraint_name in ("soc_end", "temp_end"):
            assert (
                evaluation.aggregate.agent_constraints[
                    constraint_name
                ].applicable_events
                == evaluation.aggregate.episode_count
            )
        rollout = collect_policy_rollout(
            runtime.environment,
            policy,
            evaluation_seed=19,
            episode_index=1,
            deterministic=True,
        )

        assert _replayed_economic_cost(rollout) == (
            evaluation.per_seed[0].episodes[1].economic_cost
        )
        with patch(
            "sageflex.viz_tools.dispatch.plt.close", wraps=plt.close
        ) as close_figure:
            output = plot_dispatch(
                runtime.environment,
                rollout,
                save_path=tmp_path / "dispatch.png",
                title="Selected-policy test dispatch",
            )
        figure = close_figure.call_args.args[0]
        for axis in figure.axes:
            if axis.get_ylabel() in ("SOC (%)", "Temperature (°C)"):
                assert axis.lines[0].get_markevery() == [-1]
                assert axis.lines[0].get_xdata()[-1] == config.hours
        assert not any("voltage" in axis.get_title().lower() for axis in figure.axes)
        power_curves = {
            curve.get_label(): curve.get_data().values
            for curve in figure.axes[0].patches
        }
        np.testing.assert_allclose(power_curves["fixed_load power"], 0.5)
        grid_import = power_curves.pop("Total PCC power")
        np.testing.assert_allclose(sum(power_curves.values()), grid_import, atol=1e-5)

        with patch(
            "sageflex.viz_tools.dispatch.plt.close", wraps=plt.close
        ) as close_selected:
            plot_dispatch(
                runtime.environment,
                rollout,
                save_path=tmp_path / "selected-agent.png",
                title="Selected agent; whole-system power unchanged",
                agents=[runtime.environment.agents[0]],
            )
        selected_figure = close_selected.call_args.args[0]
        selected_grid_import = next(
            curve.get_data().values
            for curve in selected_figure.axes[0].patches
            if curve.get_label() == "Total PCC power"
        )
        np.testing.assert_array_equal(selected_grid_import, grid_import)

    assert output.is_file()
    assert output.stat().st_size > 0

    trained = run_training(config)
    run_evaluation(trained.run_directory, data_path=tmp_path / "data/profiles", evaluation_seeds=(19,), max_episodes=2)
    for seed, episode in ((20, 0), (19, 2)):
        with pytest.raises(ValueError, match="episodes evaluated"):
            dispatch_runner.plot_dispatches(
                trained.run_directory, evaluation_seed=seed, episode_indices=(episode,),
            )
    first_output = tmp_path / "first-output.png"
    later_output = tmp_path / "later-output.png"
    with patch(
        "sageflex.viz_tools.dispatch.plot_dispatch",
        wraps=plot_dispatch,
    ) as draw:
        saved_paths = dispatch_runner.plot_dispatches(
            trained.run_directory,
            evaluation_seed=19,
            episode_indices=(1, 0),
            output_paths=(later_output, first_output),
        )
    assert saved_paths == (later_output, first_output)
    # Replay is chronological even when the requested output order differs.
    assert [
        (call.args[1].episode_index, call.kwargs["save_path"])
        for call in draw.call_args_list
    ] == [(0, first_output), (1, later_output)]
    assert all(path.is_file() and path.stat().st_size > 0 for path in saved_paths)
