from pathlib import Path
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "src" / "sageflex"


def test_package_tree_contains_no_windows_zone_metadata() -> None:
    stale_files = tuple(PACKAGE_ROOT.rglob("*Zone.Identifier"))

    assert stale_files == ()


def test_wheels_exclude_machine_local_profile_caches() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    exclusions = project["tool"]["uv"]["build-backend"]

    assert "**/.sageflex-cache" in exclusions["source-exclude"]
    assert "**/.sageflex-cache/**" in exclusions["source-exclude"]
    assert exclusions["wheel-exclude"] == exclusions["source-exclude"]
