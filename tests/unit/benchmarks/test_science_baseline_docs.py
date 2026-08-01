import json
from pathlib import Path
import re
import runpy
import shutil

import pytest


REPOSITORY_ROOT = Path(__file__).parents[3]
SCIENCE_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "science"
RESULTS_DIRECTORY = SCIENCE_DIRECTORY / "results"
DOCUMENTATION_PATH = REPOSITORY_ROOT / "docs" / "science-baselines.md"
RENDERER = runpy.run_path(
    str(SCIENCE_DIRECTORY / "render_baseline_docs.py")
)


def test_canonical_science_records_render_the_committed_page():
    records = RENDERER["load_records"](RESULTS_DIRECTORY)
    rendered = RENDERER["render"](records)

    assert DOCUMENTATION_PATH.read_text(encoding="utf-8") == rendered
    assert all(line == line.rstrip() for line in rendered.splitlines())


def test_canonical_science_records_do_not_expose_local_paths():
    forbidden = (
        "/home/",
        "/tmp/",
        "/root/",
        "/Users/",
        '"hostname"',
        '"local_cache_key"',
        '"local_path"',
        '"run_directory"',
    )
    for path in RESULTS_DIRECTORY.glob("*.json"):
        payload = path.read_text(encoding="utf-8")
        assert not any(value in payload for value in forbidden)
        assert re.search(r"[A-Za-z]:(?:\\\\|/)", payload) is None


def test_renderer_rejects_a_changed_seed_aggregate(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "hems-ippo-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["aggregate"]["economic_cost_mean"]["mean"] += 1.0
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="cost mean disagrees"):
        RENDERER["load_records"](results)


def test_renderer_rejects_mixed_source_commits(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "hems-ippo-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["source"]["commit"] = "0" * 40
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="cannot mix source commits"):
        RENDERER["load_records"](results)


def test_renderer_rejects_changed_constraint_frequency(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "hems-ippo-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rows"][0]["agent_constraints"]["soc_step"]["frequency"] = 0.0
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="frequency disagrees"):
        RENDERER["load_records"](results)


def test_renderer_rejects_changed_solver_counts(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "distnet-primal-dual-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rows"][0]["solvers"]["network"]["finite_residual_count"] -= 1
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="residual counts disagree"):
        RENDERER["load_records"](results)


def test_renderer_rejects_changed_episode_endings(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "hems-ippo-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rows"][0]["truncated_count"] -= 1
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="episode endings disagree"):
        RENDERER["load_records"](results)


def test_renderer_rejects_nonfinite_json_number(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "hems-ippo-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rows"][0]["solvers"]["network"]["residual_max"] = float("nan")
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite JSON number"):
        RENDERER["load_records"](results)


def test_renderer_rejects_changed_differentiability_claim(tmp_path):
    results = shutil.copytree(RESULTS_DIRECTORY, tmp_path / "results")
    path = results / "distnet-primal-dual-pilot-v1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["baseline"]["differentiability"].update(
        status="certified_fixture_only",
        certificate_id="unsupported-certificate",
    )
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="differentiability claim disagrees"):
        RENDERER["load_records"](results)
