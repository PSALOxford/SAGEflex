"""Normal sweep selection, sampling and seed grouping without learner compilation."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from sageflex.algorithm_tools import sweeps


def test_sweep_parent_uses_the_effective_provider_mapping(tmp_path, monkeypatch):
    from sageflex import build_episode_provider, load_config
    from sageflex.algorithm_tools.provenance import dataset_provenance
    from sageflex.data.profile_schema import profile_plan_manifest

    spec = _spec(tmp_path, train_seeds=(3,), candidate_count=1,
                 parameters={"learning_rate": sweeps.Grid((0.001,))})
    config_path = Path(spec.base_config_path)
    config_path.write_text(
        config_path.read_text()
        + "\nfrom copy import deepcopy\nfrom dataclasses import replace\n"
        "from sageflex import build_episode_provider\n"
        "def scaled_profiles(config, **options):\n"
        "    agents = deepcopy(config.agent_configs)\n"
        "    for agent in agents:\n"
        "        for device in agent['devices']:\n"
        "            if device['type'] == 'demand':\n"
        "                device['peak_power_kW'] *= 2\n"
        "    return build_episode_provider(replace(config, agent_configs=agents,\n"
        "        episode_provider_factory=None), **options)\n"
        "config['episode_provider_factory'] = scaled_profiles\n"
    )
    config = load_config(config_path)
    provider = build_episode_provider(config, purpose="training", data_path="data/hems")
    direct = build_episode_provider(replace(config, episode_provider_factory=None),
                                    purpose="training", data_path="data/hems")
    try:
        expected = sweeps._portable_dataset_document(dataset_provenance(provider).to_document())
        assert expected["profile_mapping"] != profile_plan_manifest(direct.profile_plan)
        expected = json.loads(sweeps.canonical_json(expected))
    finally:
        provider.close()
        direct.close()

    def train(directory, spec, parameters, seeds, device):
        return tuple(replace(_record(parameters, seed, 1.0, 0.0, None),
                             dataset_fingerprint=sweeps.fingerprint_json(expected))
                     for seed in seeds)

    monkeypatch.setattr(sweeps, "_train_seed_group", train)
    monkeypatch.setattr(sweeps, "_write_compilation_report", lambda _: None)
    sweeps.run_sweep(tmp_path / "sweep", spec, final_evaluation=False)
    parent = json.loads((tmp_path / "sweep/sweep.json").read_text())["context_identity"]["parent_lock"]
    child = json.loads((tmp_path / "sweep/selection.json").read_text())
    assert parent["dataset"] == expected
    assert parent["dataset_fingerprint"] == child["dataset_fingerprint"]


def _spec(tmp_path, **changes):
    path = tmp_path / "config.py"
    path.write_text(
        Path("tests/configs/hems/ippo_smoke_2node.py").read_text()
        + "\nconfig.update(selection_strategy='validation', validation_seeds=(11,), "
        "validation_fraction=0.25)\n"
    )
    spec = sweeps.SweepSpec(
        base_config_path=str(path),
        parameters={"learning_rate": sweeps.Grid((0.001, 0.01))},
        train_seeds=(3, 7, 11),
        num_parallel_seeds=2,
        seed_aggregation="mean",
        candidate_count=2,
        sampler_seed=19,
        execution="sequential",
        compilation_signature="fixed",
    )
    return replace(spec, **changes)


def _record(parameters, seed, score, violation, feasible):
    return sweeps.ChildRunResult(
        run_directory=f"run-{parameters['learning_rate']}-{seed}",
        validation_value=score,
        normalized_constraint_violation=violation,
        feasible=feasible,
        run_identity="a" * 64,
        dataset_fingerprint="b" * 64,
        config_fingerprint="c" * 64,
        candidate_config_fingerprint=sweeps.fingerprint_json(parameters),
        base_config_fingerprint="d" * 64,
        compilation_signature="fixed",
    )


@pytest.mark.parametrize("criterion", ("reward", "constraint"))
def test_sweep_selection_and_seed_tail(tmp_path, monkeypatch, criterion):
    spec = sweeps.load_sweep_spec(_spec(tmp_path))
    if criterion == "constraint":
        spec.base_config.selection_criterion = "constraint"
        spec.base_config.feasibility_tolerance = 0.1
    else:
        spec.base_config.selection_criterion = None  # Restore the algorithm default.
    calls = []

    def train(directory, spec, parameters, seeds, device):
        calls.append((parameters, seeds))
        high_rate = parameters["learning_rate"] == 0.01
        cost = 2.0 if high_rate else 1.0
        return tuple(
            _record(
                parameters,
                seed,
                score=cost if criterion == "constraint" else -cost,
                violation=0.0 if high_rate else 0.5,
                feasible=high_rate if criterion == "constraint" else None,
            )
            for seed in seeds
        )

    monkeypatch.setattr(sweeps, "_train_seed_group", train)
    monkeypatch.setattr(sweeps, "_write_compilation_report", lambda _: None)
    monkeypatch.setattr(sweeps, "_sweep_source_and_dataset", lambda spec, resolved: {})
    selection = sweeps.run_sweep(tmp_path / "sweep", spec, final_evaluation=False)
    assert selection.selection_criterion == criterion
    if criterion == "constraint":
        assert selection.overrides == {"learning_rate": 0.01}
        assert selection.aggregate_validation_value == 2.0
        assert selection.aggregate_normalized_constraint_violation == 0.0
    else:
        assert selection.overrides == {"learning_rate": 0.001}
        assert selection.aggregate_validation_value == -1.0
        assert selection.aggregate_normalized_constraint_violation == 0.5
    assert [seeds for _, seeds in calls] == [(3, 7), (11,), (3, 7), (11,)]
    rows = [
        json.loads(line)
        for line in (tmp_path / "sweep/child_runs.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 6


def test_random_candidates_are_reproducible_and_duplicates_train_once(
    tmp_path, monkeypatch
):
    spec = _spec(
        tmp_path,
        parameters={"learning_rate": sweeps.Choice((0.01,))},
        candidate_count=4,
    )
    calls = []

    def train(directory, spec, parameters, seeds, device):
        calls.append(seeds)
        return tuple(_record(parameters, seed, 1.0, 0.0, None) for seed in seeds)

    monkeypatch.setattr(sweeps, "_train_seed_group", train)
    monkeypatch.setattr(sweeps, "_write_compilation_report", lambda _: None)
    monkeypatch.setattr(sweeps, "_sweep_source_and_dataset", lambda spec, resolved: {})
    first = sweeps.run_sweep(tmp_path / "first", spec, final_evaluation=False)
    second = sweeps.run_sweep(tmp_path / "second", spec, final_evaluation=False)
    assert first == second
    assert calls == [(3, 7), (11,)] * 2
    assert (tmp_path / "first/sweep.json").read_bytes() == (
        tmp_path / "second/sweep.json"
    ).read_bytes()
    candidates = [
        json.loads(line)
        for line in (tmp_path / "first/candidates.jsonl").read_text().splitlines()
    ]
    assert first.candidate_id == min(row["candidate_id"] for row in candidates)
    assert len(candidates) == 4
