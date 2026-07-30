from __future__ import annotations

from importlib.resources import as_file, files
import shutil
from pathlib import Path

from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.runner_support import build_episode_provider, resolve_validation_mode
from sageflex.data.training_store import BuildTrainingStoreArgs, build_training_store


TOY_INDEX = files("sageflex.data.validation").joinpath("toy_data_index")


def _copy_dataset(src_dir, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    with as_file(src_dir) as src_path:
        shutil.copytree(src_path, dst)
    return dst


def test_grain_forces_validation_none_and_uses_artifact_manifest(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "runner_support_grain")
    artifacts_dir = build_training_store(
        BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=4)
    )

    assert resolve_validation_mode("basic", "grain") == "none"
    assert resolve_validation_mode("full", "grain") == "none"
    assert resolve_validation_mode("basic", "inmemory") == "basic"

    provider = build_episode_provider(
        provider_name="grain",
        data_path=tmp_path / "artifact_only_root",
        episodes_per_batch=1,
        num_devices=2,
        episode_length=None,
        artifacts_dir=artifacts_dir,
    )

    assert isinstance(provider, GrainEpisodeProvider)
    assert provider.manifest["schema_version"] == "training-store-0.1"
    assert provider.episode_length == int(
        provider.manifest["episode_windows"]["episode_length"]
    )
    assert provider.num_devices == int(provider.manifest["num_devices"])

    batch = next(iter(provider))
    assert set(batch.keys()) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "temperature",
    }
