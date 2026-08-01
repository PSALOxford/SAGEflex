"""Verify that release-candidate checks cannot publish by accident."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_release_workflow_builds_without_uploading() -> None:
    workflow = (WORKFLOWS / "release-checks.yml").read_text(encoding="utf-8")

    assert "contents: read" in workflow
    assert "uv build" in workflow
    assert "gh-action-pypi-publish" not in workflow
    assert "upload-artifact" not in workflow
    assert "id-token: write" not in workflow
    assert "tags:" not in workflow
