"""Focused selected-policy dispatch replay and plotting check."""

from pathlib import Path

import jax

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
    config_path.write_text(
        CONFIG.read_text(encoding="utf-8")
        + "\nconfig['data_path'] = 'profiles'\n",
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
        learner = runtime.resolved.algorithm.build(config, runtime.env)
        policy = learner.make_policy(learner.init(jax.random.PRNGKey(5)))

        def scenarios():
            iterator = runtime.scenarios.batches(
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
            runtime.env,
            policy,
            scenarios,
            evaluation_seeds=(19,),
            constraint_regime=config.constraint_regime,
            constraint_coeffs=config.constraint_coeffs,
        )
        rollout = collect_policy_rollout(
            runtime.env,
            policy,
            evaluation_seed=19,
            data_idx=1,
            deterministic=True,
        )

        assert _replayed_economic_cost(rollout) == (
            evaluation.per_seed[0].episodes[1].economic_cost
        )
        output = plot_dispatch(
            runtime.env,
            rollout,
            save_path=tmp_path / "dispatch.png",
            title="Selected-policy test dispatch",
        )

    assert output.is_file()
    assert output.stat().st_size > 0
