from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "src" / "sageflex"


def test_package_tree_contains_no_windows_zone_metadata() -> None:
    stale_files = tuple(PACKAGE_ROOT.rglob("*Zone.Identifier"))

    assert stale_files == ()
