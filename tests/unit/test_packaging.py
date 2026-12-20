from pathlib import Path
from zipfile import ZipFile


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
            assert config.data_path == "data/three_sites"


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
    assert (tmp_path / "data/three_sites/verification.json").is_file()
