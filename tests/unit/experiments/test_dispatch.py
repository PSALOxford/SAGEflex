"""Focused selected-policy dispatch replay and plotting check."""

from pathlib import Path
from unittest.mock import patch

import jax
import matplotlib.pyplot as plt
import numpy as np

from sageflex.experiments.dispatch import _replayed_economic_cost
from sageflex.experiments.evaluator import evaluate_policy
from sageflex.experiments.runtime import build_experiment
from sageflex.utils.config_loader import load_config
from sageflex.viz.dispatch import plot_dispatch
from sageflex.viz.rollouts import collect_policy_rollout


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "conf" / "hems" / "ippo_smoke_2node.py"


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
    (tmp_path / "research_hems.py").write_text(
        (ROOT / "docs/tutorials/examples/research_hems.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config_path.write_text(
        CONFIG.read_text(encoding="utf-8")
        + "\nfrom research_hems import ResearchHEMS\n"
        "class CustomLoadHEMS(HEMS):\n"
        "    device_specs = ResearchHEMS.device_specs\n"
        "config['environment'] = CustomLoadHEMS\n"
        "config['data_path'] = 'profiles'\n"
        "config['agent_configs'][0]['devices'].append(\n"
        "    dict(type='fixed_load', device_name='always_on', power_kW=0.5)\n"
        ")\n",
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
        purpose="evaluation",
        config_path=config_path,
    ) as runtime:
        learner = runtime.resolved.algorithm_definition.build_learner(config, runtime.environment)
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
            constraint_mode=config.constraint_mode,
            constraint_penalties=config.constraint_penalties,
        )
        initial_episode = next(scenarios())
        initial_state, _ = runtime.environment.reset(
            jax.random.PRNGKey(1), jax.tree.map(lambda rows: rows[0, :, 0], initial_episode.profiles),
        )
        initial_arrays = tuple(
            getattr(initial_state, field) for field in runtime.environment.physical_state_fields
        )
        explicit_start = dict(
            evaluation_seeds=(19,), initial_state_arrays=initial_arrays,
            constraint_mode=config.constraint_mode, constraint_penalties=config.constraint_penalties,
        )
        unbatched = evaluate_policy(runtime.environment, policy, scenarios, batch_size=1, **explicit_start)
        grouped = evaluate_policy(runtime.environment, policy, scenarios, batch_size=2, **explicit_start)
        assert unbatched.per_seed[0].episodes == grouped.per_seed[0].episodes
        # One battery and heat pump are checked once at each episode's end,
        # not once per timestep as with their ordinary operating limits.
        for constraint_name in ("soc_end", "temp_end"):
            assert evaluation.aggregate.agent_constraints[
                constraint_name
            ].applicable_events == evaluation.aggregate.episode_count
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
        with patch("sageflex.viz.dispatch.plt.close", wraps=plt.close) as close_figure:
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
        grid_import = power_curves.pop("grid import")
        np.testing.assert_allclose(sum(power_curves.values()), grid_import, atol=1e-5)

        with patch("sageflex.viz.dispatch.plt.close", wraps=plt.close) as close_selected:
            plot_dispatch(
                runtime.environment, rollout,
                save_path=tmp_path / "selected-agent.png",
                title="Selected agent; whole-system power unchanged",
                agents=[runtime.environment.agents[0]],
            )
        selected_figure = close_selected.call_args.args[0]
        selected_grid_import = next(
            curve.get_data().values for curve in selected_figure.axes[0].patches
            if curve.get_label() == "grid import"
        )
        np.testing.assert_array_equal(selected_grid_import, grid_import)

    assert output.is_file()
    assert output.stat().st_size > 0
