from pathlib import Path
from zipfile import ZipFile

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "src" / "sageflex"


def test_package_tree_contains_no_windows_zone_metadata() -> None:
    stale_files = tuple(PACKAGE_ROOT.rglob("*Zone.Identifier"))

    assert stale_files == ()


def test_demo_retains_nested_profile_paths_from_the_paper_archive(tmp_path, monkeypatch):
    from importlib.metadata import version
    from sageflex import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SAGEFLEX_RESOURCES", raising=False)
    with ZipFile(f"sageflex-inputs-{version('sageflex')}.zip", "w") as archive:
        archive.writestr("case_study_1/data/distnet/profiles/demand.csv", b"nested")
        archive.writestr("case_study_1/data/distnet/demand.csv", b"base")
        archive.writestr("case_study_3/data/policy_gallery/demand.csv", b"other")
    cli.main(["init", "study", "--demo", "case_study_1"])
    profiles = tmp_path / "study/data/distnet"
    assert (profiles / "profiles/demand.csv").read_bytes() == b"nested"
    assert (profiles / "demand.csv").read_bytes() == b"base"
    assert not (tmp_path / "study/data/policy_gallery").exists()


def test_demo_archive_excludes_uncertified_paper_inputs(tmp_path):
    from hashlib import sha256
    from importlib.metadata import version
    import json
    import shutil
    import subprocess
    import sys

    (tmp_path / "ci").mkdir()
    for script in ("package_demos.py", "package_benchmarks.py"):
        shutil.copyfile(PROJECT_ROOT / "ci" / script, tmp_path / "ci" / script)
    release = version("sageflex")
    inputs = tmp_path / f"sageflex-inputs-{release}.zip"
    prefix = "case_study_1/data/distnet/"
    profiles = {"profiles/demand.csv": sha256(b"example").hexdigest()}
    with ZipFile(inputs, "w") as bundle:
        bundle.writestr(prefix + "verification.json", json.dumps({"files": profiles}))
        bundle.writestr(prefix + "profiles/demand.csv", b"example")
        bundle.writestr(prefix + "DATA_LICENSES.md", b"terms")
    command = [sys.executable, "ci/package_demos.py", "dist", "--demo", "case_study_1", "--include-inputs"]
    subprocess.run(command, cwd=tmp_path, check=True)
    with ZipFile(tmp_path / f"dist/sageflex-case_study_1-{release}.zip") as demo:
        assert demo.read("data/distnet/profiles/demand.csv") == b"example"
        assert demo.read("data/distnet/DATA_LICENSES.md") == b"terms"

    with ZipFile(inputs, "a") as bundle:
        bundle.writestr(prefix + "profiles/private-source.csv", b"private")
    rejected = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "Unexpected paper input" in rejected.stderr


@pytest.mark.parametrize("interface", ["python", "cli"])
def test_download_paper_profiles_from_inside_a_project(tmp_path, monkeypatch, interface):
    from hashlib import sha256
    import json
    import subprocess
    import sys

    import sageflex
    from sageflex import cli

    project = tmp_path / "study"
    if interface == "python":
        assert sageflex.init_project(project) == project
    else:
        cli.main(["init", str(project)])
    profiles = tmp_path / "policy_gallery"
    profiles.mkdir()
    demand = b"time_idx,demand_id,demand\n0,0,0.25\n"
    (profiles / "demand.csv").write_bytes(demand)
    record = {"files": {"demand.csv": sha256(demand).hexdigest()}}
    (profiles / "verification.json").write_text(json.dumps(record))
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "ci/package_benchmarks.py"), "--dataset", str(profiles)],
        check=True, cwd=tmp_path,
    )
    monkeypatch.setenv("SAGEFLEX_RESOURCES", str(tmp_path))
    monkeypatch.chdir(project / "scripts")
    installed = project / "data/policy_gallery"
    if interface == "python":
        assert sageflex.download_dataset("policy_gallery") == installed
    else:
        cli.main(["download", "policy_gallery"])
    assert (installed / "demand.csv").read_bytes() == demand
    assert json.loads((installed / "verification.json").read_text()) == record


def test_three_site_tutorials_load_without_a_demo_project(tmp_path, monkeypatch):
    from sageflex.algorithms.gradmap import GRADMAP
    from sageflex.algorithms.ippo import IPPO
    from sageflex.algorithms.mappo import MAPPO
    from sageflex.algorithms.qmix import QMIX
    from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    for environment in (HEMS, DistNetEnv, TransDistNetEnv):
        for algorithm in (IPPO, MAPPO, QMIX, GRADMAP):
            config = three_site_dispatch(environment, algorithm)
            assert config.environment is environment
            assert config.algorithm is algorithm
            assert config.data_path == "data/three_sites/train"


def test_tutorial_configs_are_editable_without_generating_python_files(tmp_path, monkeypatch):
    from sageflex.algorithms.mappo import MAPPO
    from sageflex.envs import DistNetEnv
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    base = three_site_dispatch(DistNetEnv, MAPPO, learning_rate=0.0005)
    shared = three_site_dispatch(DistNetEnv, MAPPO, split_battery=True, share_parameters=True)
    assert base.config_source_path is shared.config_source_path is None
    assert not (tmp_path / "results").exists()
    assert base.learning_rate == 0.0005
    assert shared.agent_parameter_groups == {
        "A": "one_battery", "B": "one_battery",
    }
    for name in ("train", "test"):
        assert (tmp_path / "data/three_sites" / name / "verification.json").is_file()
