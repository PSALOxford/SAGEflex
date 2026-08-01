"""Prevent internal release checks from becoming a publication path."""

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


def test_no_workflow_can_publish_the_internal_package() -> None:
    workflows = tuple(WORKFLOWS.glob("*.y*ml"))
    workflow_names = {path.name for path in workflows}
    all_workflows = "\n".join(
        path.read_text(encoding="utf-8") for path in workflows
    )

    assert all("publish" not in name.lower() for name in workflow_names)
    for forbidden in (
        "gh-action-pypi-publish",
        "id-token: write",
        "repository-url: https://test.pypi",
        "tags:",
        "upload-artifact",
    ):
        assert forbidden not in all_workflows
