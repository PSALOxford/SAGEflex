"""End-to-end deterministic evidence for transactional chunk resume."""

from __future__ import annotations

from dataclasses import replace
import gc
import json
from pathlib import Path
import weakref

import jax
import numpy as np
import pytest

from sageflex.algorithms.ippo import IPPOLearnerState
from sageflex.algorithms import ippo, mappo, qmix
from sageflex.algorithm_tools import training
from sageflex.algorithm_tools.artifacts import RunBundle, read_metrics
from sageflex.evaluation.runs import run_evaluation
from sageflex.algorithm_tools.configuration import load_config


ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "tests/configs/hems/ippo_smoke_2node.py"


def _config_file(tmp_path: Path, create_verified_data_package) -> Path:
    (tmp_path / "src" / "sageflex").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'sageflex-resume-test'\n",
        encoding="utf-8",
    )
    path = tmp_path / "resume_config.py"
    (tmp_path / "profile_reader.py").write_text(
        "from dataclasses import replace\n"
        "from sageflex import build_episode_provider\n"
        "def profiles(config, **options):\n"
        "    return build_episode_provider(replace(config, episode_provider_factory=None), **options)\n"
    )
    path.write_text(
        BASE_CONFIG.read_text(encoding="utf-8")
        + "\nfrom profile_reader import profiles\nconfig['episode_provider_factory'] = profiles\n"
        + "\nconfig['training_updates'] = 4\n"
        + "config['updates_per_chunk'] = 2\n"
        + "config['checkpoint_interval_chunks'] = 1\n"
        + "config['validation_fraction'] = 0.0\n"
        + "config['data_path'] = 'profiles'\n"
        + f"config['runs_directory'] = {str(tmp_path / 'runs')!r}\n",
        encoding="utf-8",
    )
    create_verified_data_package(
        tmp_path / "data" / "profiles",
        config=load_config(str(path)),
        episode_hours=1,
    )
    return path


def _validation_config_file(tmp_path: Path, create_verified_data_package) -> Path:
    path = _config_file(tmp_path, create_verified_data_package)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            "config['selection_strategy'] = 'validation'\n"
            "config['validation_fraction'] = 0.25\n"
            "config['validation_seeds'] = (3, 7)\n"
            "config['validation_interval_chunks'] = 1\n"
        )
    return path


def _scientific_metrics(run_directory: Path) -> list[dict]:
    return [
        {
            "kind": record.kind,
            "split": record.split,
            "step": record.step,
            "sample_count": record.sample_count,
            "seed": record.seed,
            "episode_ids": record.episode_ids,
            "metrics": dict(record.metrics),
        }
        for record in read_metrics(run_directory / "metrics.jsonl")
    ]


def _bundle_bytes(run_directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(run_directory).as_posix(): path.read_bytes()
        for path in run_directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.skipif(len(jax.local_devices()) < 2, reason="Requires two local devices.")
@pytest.mark.parametrize("rollout_steps", (1, 4), ids=("mid-episode", "episode-boundary"))
def test_saved_checkpoint_can_change_environment_device_count(
    tmp_path, create_verified_data_package, monkeypatch, rollout_steps,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    config_path.write_text(
        config_path.read_text()
        + "\nconfig['num_parallel_envs'] = 4\n"
        + f"config['steps_per_environment_per_update'] = {rollout_steps}\n"
    )
    config = load_config(config_path)
    reference = training.run_training(config, output_directory=tmp_path / "reference")

    update_chunk = ippo._update_chunk
    completed_chunks = 0

    def stop_at_saved_checkpoint(*args, **kwargs):
        nonlocal completed_chunks
        completed_chunks += 1
        if completed_chunks == 2:
            raise KeyboardInterrupt
        return update_chunk(*args, **kwargs)

    monkeypatch.setattr(ippo, "_update_chunk", stop_at_saved_checkpoint)
    run_directory = tmp_path / "partitioned"
    with pytest.raises(KeyboardInterrupt):
        training.run_training(config, output_directory=run_directory)
    monkeypatch.setattr(ippo, "_update_chunk", update_chunk)
    resumed = training.run_training(
        config, resume_from=run_directory,
        resume_options={"training_device_ids": (0, 1)},
    )
    assert resumed.completed_updates == reference.completed_updates == 4
    assert RunBundle.open(run_directory).identity == RunBundle.open(reference.run_directory).identity
    assert load_config(run_directory / "config.py").training_device_ids == config.training_device_ids
    settings = json.loads((run_directory / "metadata.json").read_text())["details"]
    assert settings["last_resume_operational_config"]["training_device_ids"] == [0, 1]
    expected = _scientific_metrics(reference.run_directory)
    actual = _scientific_metrics(run_directory)
    for before, after in zip(expected, actual, strict=True):
        assert {k: v for k, v in before.items() if k != "metrics"} == {
            k: v for k, v in after.items() if k != "metrics"
        }
        np.testing.assert_allclose(
            list(after["metrics"].values()), list(before["metrics"].values()),
            rtol=8e-5, atol=8e-6,
        )


@pytest.mark.parametrize("rollout_steps", (3, 4), ids=("short-rollouts", "full-episodes"))
def test_seed_batch_retains_independent_metrics_and_policy_selection(
    tmp_path,
    create_verified_data_package,
    monkeypatch,
    rollout_steps,
):
    """Batching must not mix seed state, episode schedules, or validation scores."""
    learner_references = []
    build_experiment = training.build_experiment

    def record_learner_lifetime(*args, **kwargs):
        runtime = build_experiment(*args, **kwargs)
        learner_references.append(weakref.ref(runtime.learner.update.__self__))
        return runtime

    monkeypatch.setattr(training, "build_experiment", record_learner_lifetime)
    base = _validation_config_file(tmp_path, create_verified_data_package)
    base.write_text(base.read_text() + f"\nconfig['steps_per_environment_per_update'] = {rollout_steps}\n")
    paths = []
    for seed in (3, 7):
        path = tmp_path / f"seed_{seed}.py"
        path.write_text(base.read_text() + f"\nconfig['seed'] = {seed}\n")
        paths.append(path)
    configs = tuple(load_config(path) for path in paths)
    serial = tuple(
        training.run_training(
            config, output_directory=tmp_path / f"serial_{config.seed}"
        )
        for config in configs
    )
    batched = training.run_seed_training(
        configs,
        output_directories=tuple(
            tmp_path / f"batch_{config.seed}" for config in configs
        ),
    )
    for reference, observed in zip(serial, batched, strict=True):
        assert observed.completed_updates == reference.completed_updates == 4
        expected_metrics = _scientific_metrics(reference.run_directory)
        actual_metrics = _scientific_metrics(observed.run_directory)
        assert len(actual_metrics) == len(expected_metrics)
        for expected, actual in zip(expected_metrics, actual_metrics, strict=True):
            assert {k: v for k, v in actual.items() if k != "metrics"} == {
                k: v for k, v in expected.items() if k != "metrics"
            }
            assert actual["metrics"].keys() == expected["metrics"].keys()
            np.testing.assert_allclose(
                list(actual["metrics"].values()),
                list(expected["metrics"].values()),
                rtol=2e-5,
                atol=2e-6,
            )
        expected_selection = json.loads(
            (reference.run_directory / "selection.json").read_text()
        )
        actual_selection = json.loads(
            (observed.run_directory / "selection.json").read_text()
        )
        assert actual_selection["step"] == expected_selection["step"]
        assert (
            RunBundle.open(observed.run_directory).identity
            == RunBundle.open(reference.run_directory).identity
        )

    # A completed sweep must not retain learners through a global JIT cache.
    gc.collect()
    assert all(reference() is None for reference in learner_references)


@pytest.mark.parametrize("algorithm_module", (ippo, mappo, qmix), ids=("ippo", "mappo", "qmix"))
def test_short_rollout_training_resumes_current_profile_batch(
    tmp_path, create_verified_data_package, monkeypatch, algorithm_module,
):
    """A checkpoint between fragments must retain both physical state and day."""
    from sageflex import train

    config_path = _config_file(tmp_path, create_verified_data_package)
    name = algorithm_module.ALGORITHM_NAME
    config_path.write_text(
        config_path.read_text()
        + f"\nfrom sageflex.algorithms.{name} import {name.upper()}\n"
        + f"config['algorithm'] = {name.upper()}\n"
        + "config['steps_per_environment_per_update'] = 3\n"
        + "config['updates_per_chunk'] = 1\n"
        + ("\nfor key in ('ppo_epochs', 'num_minibatches', 'gae_lambda', 'clip_epsilon', "
           "'entropy_coefficient', 'value_loss_coefficient', 'initial_log_std', "
           "'activation', 'anneal_learning_rate'):\n    config.pop(key)\n"
           "config.update(replay_capacity=64, replay_batch_size=4, learning_starts=1, "
           "gradient_steps_per_update=1, mixer_embedding_dim=4, mixer_hypernet_hidden_dim=4)\n"
           if algorithm_module is qmix else ""),
    )
    config = load_config(config_path)
    reference = train(config)
    update_chunk = algorithm_module._update_chunk
    calls = 0

    def stop_after_first_checkpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return update_chunk(*args, **kwargs)

    monkeypatch.setattr(algorithm_module, "_update_chunk", stop_after_first_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        train(config)
    checkpoint_run = next(
        path for path in Path(config.runs_directory).iterdir()
        if path != reference.run_directory
    )
    monkeypatch.setattr(algorithm_module, "_update_chunk", update_chunk)
    resumed = train(config, resume_from=str(checkpoint_run))
    assert resumed.completed_updates == reference.completed_updates == 4
    assert _scientific_metrics(checkpoint_run) == _scientific_metrics(reference.run_directory)
    rows = [r for r in read_metrics(checkpoint_run / "metrics.jsonl") if r.kind == "train" and r.step > 0]
    assert [r.sample_count for r in rows] == [3, 4, 7, 8]
    assert rows[0].episode_ids == rows[1].episode_ids
    assert rows[2].episode_ids == rows[3].episode_ids
    assert rows[0].episode_ids != rows[2].episode_ids


def test_training_and_saved_run_evaluation_accept_network_array_parameters(
    tmp_path,
    create_verified_data_package,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    (tmp_path / "custom_network.py").write_text(
        """
from flax import struct
import jax
import jax.numpy as jnp
from sageflex.networks import CopperPlateNetwork

@struct.dataclass
class MeterEfficiencyNetwork(CopperPlateNetwork):
    efficiency: jax.Array = struct.field(
        default_factory=lambda: jnp.asarray([0.8], dtype=jnp.float32)
    )

    def step(self, state, p_kW, q_kVAr, profile_values=None):
        return super().step(
            state, p_kW * self.efficiency, q_kVAr, profile_values
        )

""",
        encoding="utf-8",
    )
    config_path.write_text(
        config_path.read_text()
        + """
from custom_network import MeterEfficiencyNetwork
config['environment_options'] = dict(network=MeterEfficiencyNetwork(
    num_meters=1,
    pcc_import_limit_kW=20.0,
    pcc_export_limit_kW=20.0,
))
""",
        encoding="utf-8",
    )
    trained = training.run_training(load_config(config_path))
    assert trained.completed_updates == 4
    assert not trained.interrupted
    saved = json.loads((trained.run_directory / "resolved_config.json").read_text())
    efficiency = saved["config"]["environment_options"]["network"]["efficiency"][
        "array"
    ]
    assert efficiency["dtype"] == "float32"
    assert efficiency["shape"] == [1]
    assert efficiency["values"] == pytest.approx([0.8])

    # The run imports the project network without reading the initial configuration.
    config_path.unlink()
    evaluated = run_evaluation(
        trained.run_directory, data_path=tmp_path / "data/profiles",
        evaluation_seeds=(5,),
        max_episodes=1,
    )
    assert evaluated.aggregate.episode_count == 1


@pytest.mark.parametrize(
    "definition_file", ("config", "local_module", "deferred_module")
)
def test_training_rejects_source_edits_after_config_loading(
    tmp_path,
    create_verified_data_package,
    definition_file,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    environment_source = """
from sageflex.envs import HEMS

REWARD_SCALE = 1.0

class ResearchHEMS(HEMS):
    def rewards(self, *args, **kwargs):
        rewards = super().rewards(*args, **kwargs)
        return rewards * REWARD_SCALE
"""
    if definition_file == "deferred_module":
        edited_path = tmp_path / "reward_terms.py"
        edited_path.write_text("REWARD_SCALE = 1.0\n", encoding="utf-8")
        import_environment = environment_source.replace(
            "REWARD_SCALE = 1.0", ""
        ).replace(
            "    def rewards(self, *args, **kwargs):",
            "    @staticmethod\n"
            "    def reward_scale():\n"
            "        from reward_terms import REWARD_SCALE\n"
            "        return REWARD_SCALE\n\n"
            "    def rewards(self, *args, **kwargs):\n"
            "        REWARD_SCALE = self.reward_scale()",
        )
    elif definition_file == "config":
        edited_path = config_path
        import_environment = environment_source
    else:
        edited_path = tmp_path / "research_env.py"
        edited_path.write_text(environment_source, encoding="utf-8")
        import_environment = "\nfrom research_env import ResearchHEMS\n"
    config_path.write_text(
        config_path.read_text()
        + import_environment
        + "\nconfig['environment'] = ResearchHEMS\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    if definition_file == "deferred_module":
        assert config.environment.reward_scale() == 1.0
    # Ordinary dataclass copies must retain their loader provenance too.
    config = replace(config)
    edited_path.write_text(
        edited_path.read_text().replace("REWARD_SCALE = 1.0", "REWARD_SCALE = 2.0"),
        encoding="utf-8",
    )

    # A notebook may retain the old class while its source on disk has changed.
    # Saving the new file beside a policy trained with the old class is invalid.
    with pytest.raises(ValueError, match="changed since.*load_config"):
        training.run_training(config)
    assert not (tmp_path / "runs").exists()

    refreshed = training.run_training(load_config(config_path))
    evaluated = run_evaluation(
        refreshed.run_directory, data_path=tmp_path / "data/profiles",
        evaluation_seeds=(5,),
        max_episodes=1,
    )
    assert refreshed.completed_updates == 4
    assert evaluated.aggregate.episode_count == 1


def test_notebook_learning_rate_changes_policy_without_a_config_file(tmp_path, monkeypatch):
    import sageflex
    from sageflex.algorithms.ippo import IPPO
    from sageflex.envs import HEMS
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    config = three_site_dispatch(HEMS, IPPO)
    config.hours = 24
    config.dt = 1
    config.data_path = Path(config.data_path).resolve()
    config.training_updates = np.int64(2)
    config.num_parallel_envs = np.int8(8)
    config.steps_per_environment_per_update = np.int8(24)
    config.num_minibatches = np.int8(4)
    config.activation = np.str_("tanh")
    config.selection_strategy = "final"
    config.validation_fraction = 0.0
    config.validation_seeds = ()
    config.learning_rate = 0.0
    fixed = sageflex.train(config).run_directory
    config.learning_rate = np.float32(0.001)
    learned = sageflex.train(config).run_directory
    config.agent_configs[0]["devices"][0]["capacity"] = 2000.0
    fixed_cost = sageflex.evaluate(fixed, data_path="three_sites/test", nominal_reset=True).aggregate.economic_cost_mean
    learned_cost = sageflex.evaluate(learned, data_path="three_sites/test", nominal_reset=True).aggregate.economic_cost_mean
    assert fixed_cost != pytest.approx(learned_cost)
    assert sageflex.load_config(fixed / "config.py").learning_rate == 0.0
    replay = sageflex.load_config(learned / "config.py")
    assert replay.learning_rate == np.float32(0.001)
    assert replay.agent_configs[0]["devices"][0]["capacity"] == 1200.0
    assert not (learned / "effective_config.pkl").exists()
    assert not (tmp_path / "results/runs/configs").exists()

    # A packaging change preserves the evaluated policy but fails exact reproduction.
    monkeypatch.setattr("sageflex.algorithm_tools.provenance._package_tree_digest", lambda _: "b" * 64)
    with pytest.warns(RuntimeWarning, match="package contents"):
        repeated = sageflex.evaluate(learned, data_path="three_sites/test", nominal_reset=True)
    assert repeated.aggregate.economic_cost_mean == learned_cost
    report = json.loads((learned / "evaluation.json").read_text())
    assert report["runtime"]["source"]["package_tree_sha256"] == "b" * 64
    with pytest.raises(ValueError, match="source_fingerprint"):
        sageflex.evaluate(learned, data_path="three_sites/test", strict_source=True)

    # Change a copy to start a new experiment. Never change a verified run in place.
    (learned / "config.py").write_bytes((fixed / "config.py").read_bytes())
    with pytest.raises(ValueError, match="config.py was modified"):
        sageflex.evaluate(learned, data_path="three_sites/test")


def test_evaluation_uses_named_profiles_and_saved_training_statistics(tmp_path, monkeypatch):
    import sageflex
    from sageflex.algorithms.ippo import IPPO
    from sageflex.envs import HEMS
    from sageflex.evaluation.runs import open_evaluation_runtime
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    config = three_site_dispatch(HEMS, IPPO, training_updates=1, num_parallel_envs=4)
    run = sageflex.train(config).run_directory
    with pytest.raises(TypeError, match="data_path"):
        sageflex.evaluate(run)
    diagnostic = sageflex.evaluate(run, data_path=config.data_path)
    assert diagnostic.aggregate.episode_count == 9
    first = json.loads((run / "evaluation.json").read_text())
    Path(config.data_path).rename(tmp_path / "archived")
    held_out = sageflex.evaluate(run, data_path="three_sites/test")
    assert held_out.aggregate.episode_count == 3
    second = json.loads((run / "evaluation.json").read_text())
    report = run / "evaluations" / f"{second['evaluation_id']}.json"
    original = report.read_bytes()
    repeated = sageflex.evaluate(run, data_path="three_sites/test")
    assert repeated.aggregate.economic_cost_mean == held_out.aggregate.economic_cost_mean
    assert report.read_bytes() == original
    assert json.loads((run / "evaluation.json").read_text()) == second
    assert first["protocol"]["dataset_fingerprint"] != second["protocol"]["dataset_fingerprint"]
    assert (run / "evaluations" / f"{first['evaluation_id']}.json").is_file()
    recorded = json.loads((run / "metadata.json").read_text())["normalization"]
    assert recorded["training_episode_ids"] == list(range(6))
    with open_evaluation_runtime(RunBundle.open(run)) as runtime:
        provider = runtime.episode_provider
        assert provider.splits == {"test": (0, 1, 2)}
        for name, actual in provider.get_normalization_stats("train").items():
            np.testing.assert_array_equal(actual, recorded["parameters"][name])
    with pytest.raises(ValueError, match="Replay dataset"):
        sageflex.plot_dispatch(run, episode_index=0, data_path=tmp_path / "archived")


def test_evaluation_caps_episode_limit_without_repeating_test_data(
    tmp_path,
    create_verified_data_package,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    trained = training.run_training(load_config(str(config_path)))
    train_splits = json.loads((trained.run_directory / "dataset.json").read_text())[
        "dataset"
    ]["split_episode_ids"]
    assert set(train_splits) == {"train", "validation"}
    test_ids = list(range(8))

    for mode in ("independent", "chronological_carry"):
        for limit in (1, 100):
            evaluated = run_evaluation(
                trained.run_directory, data_path=tmp_path / "data/profiles",
                evaluation_seeds=(5,),
                mode=mode,
                max_episodes=limit,
            )
            assert evaluated.aggregate.episode_count == min(limit, len(test_ids))
            assert [
                episode.source_block_id for episode in evaluated.per_seed[0].episodes
            ] == test_ids[:limit]
            report = json.loads((trained.run_directory / "evaluation.json").read_text())
            assert report["protocol"]["requested_max_episodes"] == limit


@pytest.mark.parametrize(
    "strategy, criterion", [("final", "reward"), ("final", "constraint"), ("validation", "reward")]
)
def test_policy_validation_summary_on_redirected_console(
    tmp_path, create_verified_data_package, capsys, strategy, criterion
):
    config = load_config(_validation_config_file(tmp_path, create_verified_data_package))
    config.selection_strategy = strategy
    config.selection_criterion = criterion
    config.updates_per_chunk = 1
    config.validation_interval_chunks = 3
    if strategy == "validation":
        config.learning_rate = 0.0  # Tied scores must select the initial policy.
    trained = training.run_training(config)
    output = capsys.readouterr().out
    output.encode("cp1252")
    step = 4 if strategy == "final" else 0
    assert f"Selected policy: update {step} ({strategy})" in output
    assert "Feasible:" not in output
    assert trained.completed_updates == 4
    selection = json.loads((trained.run_directory / "selection.json").read_text())
    assert trained.selected_step == selection["step"] == step
    if strategy == "final":
        assert "best=" not in output
        assert selection["policy"] == "policies/final.msgpack"
        assert not list((trained.run_directory / "policies").glob("validation_*.msgpack"))
    else:
        assert trained.validation_score == selection["score"]
        assert trained.constraint_violation == selection["normalized_constraint_violation"]
    records = read_metrics(trained.run_directory / "metrics.jsonl")
    rows = [r for r in records if r.split == "validation"]
    assert [r.step for r in rows] == [0, 0, 3, 3, 4, 4]
    selected = [r.metrics for r in rows if r.step == step]
    assert trained.aggregate is not None
    assert trained.aggregate.episode_count == sum(len(r.episode_ids) for r in rows if r.step == step)
    assert trained.aggregate.step_count == sum(r.sample_count for r in rows if r.step == step)
    for name in ("episode_return_mean", "economic_cost_mean", "normalized_constraint_violation_mean"):
        assert getattr(trained.aggregate, name) == pytest.approx(np.mean([m[name] for m in selected]))
    metric = "episode_return_mean" if criterion == "reward" else "economic_cost_mean"
    aggregate = np.mean if criterion == "reward" else max
    assert trained.validation_score == pytest.approx(np.mean([m[metric] for m in selected]))
    assert trained.constraint_violation == pytest.approx(
        aggregate([m["normalized_constraint_violation_mean"] for m in selected])
    )
    assert ("Worst-seed mean" in output) == (criterion == "constraint")
    evaluated = run_evaluation(trained.run_directory, data_path=tmp_path / "data/profiles", evaluation_seeds=(5,), max_episodes=1)
    test_output = capsys.readouterr().out
    test_output.encode("cp1252")
    assert "Test | seeds=1 | mode=independent" in test_output
    assert "Report: " in test_output
    for report, text in ((trained, output), (evaluated, test_output)):
        means = report.aggregate
        assert f"in {report.wall_time_seconds:.2f}s" in text
        assert f"Mean episode return: {means.episode_return_mean:.6g}" in text
        assert f"Mean economic cost: {means.economic_cost_mean:.6g}" in text
        assert f"Mean normalized constraint violation: {means.normalized_constraint_violation_mean:.6g}" in text


def test_validation_transfers_full_learner_only_for_checkpoints(
    tmp_path,
    monkeypatch,
    create_verified_data_package,
):
    config_path = _validation_config_file(tmp_path, create_verified_data_package)
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write(
            "config['updates_per_chunk'] = 1\n"
            "config['checkpoint_interval_chunks'] = 2\n"
        )
    transferred_updates = []
    original_device_get = jax.device_get

    def record_state_transfer(tree):
        for leaf in jax.tree.leaves(
            tree,
            is_leaf=lambda leaf: isinstance(leaf, IPPOLearnerState),
        ):
            if isinstance(leaf, IPPOLearnerState):
                transferred_updates.append(int(leaf.update_count))
        return original_device_get(tree)

    monkeypatch.setattr(jax, "device_get", record_state_transfer)
    trained = training.run_training(load_config(str(config_path)))

    # Validation runs at every update, but only updates 0, 2, and 4 save the
    # complete resumable state. Warmup and policy exports need no such copy.
    assert transferred_updates == [0, 2, 4]
    assert {
        record.step
        for record in read_metrics(trained.run_directory / "metrics.jsonl")
        if record.kind == "evaluation"
    } == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("max_resume_checkpoints", (None, 1))
def test_explicit_checkpoint_resume_matches_uninterrupted_run(
    tmp_path,
    monkeypatch,
    create_verified_data_package,
    max_resume_checkpoints,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write(f"config['max_resume_checkpoints'] = {max_resume_checkpoints!r}\n")
    config = load_config(str(config_path))
    config.learning_rate = 0.001
    config.agent_configs[0]["devices"][0]["capacity"] = 12.0
    uninterrupted = training.run_training(config)

    completed_bytes = _bundle_bytes(uninterrupted.run_directory)
    with pytest.raises(ValueError, match="already completed; nothing to resume"):
        training.run_training(config, resume_from=uninterrupted.run_directory)
    assert _bundle_bytes(uninterrupted.run_directory) == completed_bytes
    with pytest.raises(ValueError, match="run directory, not a checkpoint"):
        training.run_training(
            config,
            resume_from=uninterrupted.run_directory / "policies" / "final.msgpack",
        )

    original = ippo._update_chunk
    chunk_calls = 0

    def interrupt_second_chunk(*args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        if chunk_calls == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(ippo, "_update_chunk", interrupt_second_chunk)
    # Output controls must round-trip without changing scientific identity.
    config.run_name = "interactive"
    config.runs_directory = str(tmp_path / "other")
    checkpoint_run = tmp_path / "checkpoint_run"
    with pytest.raises(KeyboardInterrupt):
        training.run_training(config, output_directory=checkpoint_run)
    researcher_note = checkpoint_run / "checkpoints" / "notes.txt"
    researcher_note.write_text("Do not prune researcher files.\n")
    # A copied checkpoint with another algorithm identity is not owned by this run.
    foreign_checkpoint = checkpoint_run / "checkpoints" / "resume_00000001.msgpack"
    foreign_bytes = (
        (uninterrupted.run_directory / "checkpoints" / "resume_00000004.msgpack")
        .read_bytes()
        .replace(
            b'"algorithm":"ippo"',
            b'"algorithm":"qmix"',
            1,
        )
    )
    foreign_checkpoint.write_bytes(foreign_bytes)
    if max_resume_checkpoints == 1:
        (checkpoint_run / "checkpoints" / "resume_00000000.msgpack").mkdir()

    monkeypatch.setattr(ippo, "_update_chunk", original)
    original_config = config_path.read_text()
    if max_resume_checkpoints is None:
        interrupted_bytes = _bundle_bytes(checkpoint_run)
        for options, error in (
            ({"learning_rate": 0.02}, "Unsupported resume options"),
        ):
            with pytest.raises(ValueError, match=error):
                training.run_training(
                    load_config(config_path),
                    resume_from=checkpoint_run,
                    resume_options=options,
                )
        assert _bundle_bytes(checkpoint_run) == interrupted_bytes

    config.learning_rate = 0.1
    config.agent_configs[0]["devices"][0]["capacity"] = 16.0
    # Resuming in another session must not execute the edited source.
    config_path.write_text("raise RuntimeError('original file no longer usable')\n")
    resumed = training.run_training(
        resume_from=checkpoint_run,
        resume_options={"log_each_update": True, "evaluation_batch_size": 2},
    )

    from sageflex.evaluation.runs import open_evaluation_runtime

    with open_evaluation_runtime(RunBundle.open(resumed.run_directory), data_path=tmp_path / "data/profiles") as runtime:
        assert runtime.config.learning_rate == 0.001
        assert runtime.config.run_name == "interactive"
        assert runtime.environment.all_device_instances[0].battery_capacity == 12.0
    assert not resumed.interrupted
    assert resumed.completed_updates == uninterrupted.completed_updates == 4
    saved = load_config(resumed.run_directory / "config.py")
    assert saved.learning_rate == 0.001
    assert saved.agent_configs[0]["devices"][0]["capacity"] == 12.0
    assert json.loads((resumed.run_directory / "metadata.json").read_text())["details"]["source_config_text"] == original_config
    resume_settings = json.loads((resumed.run_directory / "metadata.json").read_text())[
        "details"
    ]["last_resume_operational_config"]
    assert resume_settings["log_each_update"] is True
    assert resume_settings["evaluation_batch_size"] == 2
    assert (
        RunBundle.open(resumed.run_directory).identity
        == RunBundle.open(uninterrupted.run_directory).identity
    )
    assert _scientific_metrics(resumed.run_directory) == _scientific_metrics(
        uninterrupted.run_directory
    )
    assert (resumed.run_directory / "policies" / "final.msgpack").read_bytes() == (
        uninterrupted.run_directory / "policies" / "final.msgpack"
    ).read_bytes()
    assert (
        resumed.run_directory / "checkpoints" / "resume_00000004.msgpack"
    ).read_bytes() == (
        uninterrupted.run_directory / "checkpoints" / "resume_00000004.msgpack"
    ).read_bytes()
    assert json.loads((resumed.run_directory / "selection.json").read_text()) == (
        json.loads((uninterrupted.run_directory / "selection.json").read_text())
    )
    assert researcher_note.read_text() == "Do not prune researcher files.\n"
    assert foreign_checkpoint.read_bytes() == foreign_bytes
    checkpoint_names = sorted(
        path.name
        for path in (resumed.run_directory / "checkpoints").glob("resume_*.msgpack")
        if path.is_file() and path != foreign_checkpoint
    )
    if max_resume_checkpoints == 1:
        assert checkpoint_names == ["resume_00000004.msgpack"]
    else:
        assert checkpoint_names == [
            "resume_00000000.msgpack",
            "resume_00000002.msgpack",
            "resume_00000004.msgpack",
        ]

    config_path.unlink()
    evaluation = run_evaluation(
        uninterrupted.run_directory, data_path=tmp_path / "data/profiles",
        evaluation_seeds=(5,),
        max_episodes=1,
    )
    assert evaluation.aggregate.episode_count == 1


def test_latest_checkpoint_uses_numeric_update_order(tmp_path: Path) -> None:
    checkpoint_directory = tmp_path / "checkpoints"
    checkpoint_directory.mkdir()
    older = checkpoint_directory / "resume_99999999.msgpack"
    newer = checkpoint_directory / "resume_100000000.msgpack"
    older.touch()
    newer.touch()

    assert training._latest_checkpoint(tmp_path) == newer
