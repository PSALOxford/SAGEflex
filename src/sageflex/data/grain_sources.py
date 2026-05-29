from __future__ import annotations

import json
from pathlib import Path

import grain
import numpy as np

from .artifacts_contract import (
    TRAINING_STORE_MANIFEST_NAME,
)
from .training_store import (
    load_and_validate_artifacts_manifest,
)

class GrainEpisodeDataSource(grain.sources.RandomAccessDataSource):
    """Random-access datasource over SAGEflex training artifacts.

    The source reads artifact arrays with ``mmap_mode='r'`` so episode data is fetched
    lazily from disk-backed numpy arrays.
    """

    SIGNALS_WITH_DEVICE_AXIS = ("import_price", "export_price", "demand", "solar")
    SCALAR_SIGNALS = ("temperature",)
    ALL_SIGNALS = SIGNALS_WITH_DEVICE_AXIS + SCALAR_SIGNALS

    def __init__(self, dataset_dir: Path, artifacts_dir: Path | None = None):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.artifacts_dir = (
            Path(artifacts_dir).resolve()
            if artifacts_dir is not None
            else self._resolve_artifacts_dir(self.dataset_dir)
        )
        self.manifest_path = self.artifacts_dir / TRAINING_STORE_MANIFEST_NAME
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Artifacts manifest not found: [{self.manifest_path}]. "
                "Generate artifacts with `uv run python src/sageflex/data/build_training_store.py <dataset_dir>`."
            )
        self.manifest = load_and_validate_artifacts_manifest(self.manifest_path)

        self.signal_arrays: dict[str, np.ndarray] = {}
        for signal_name in self.ALL_SIGNALS:
            try:
                rel_path = self.manifest["signals"][signal_name]["path"]
            except KeyError as exc:
                raise KeyError(
                    f"Artifacts manifest missing signal entry [{signal_name}] in [signals]. "
                    f"Manifest: {self.manifest_path}"
                ) from exc
            signal_path = self.artifacts_dir / rel_path
            try:
                self.signal_arrays[signal_name] = np.load(
                    signal_path,
                    mmap_mode="r",
                )
            except Exception as exc:
                raise FileNotFoundError(
                    f"Failed to load artifact signal [{signal_name}] from [{signal_path}]. "
                    "Rebuild artifacts with "
                    "`uv run python src/sageflex/data/build_training_store.py <dataset_dir>`."
                ) from exc

        self.episode_windows = np.load(
            self.artifacts_dir / self.manifest["episode_windows"]["path"],
            mmap_mode="r",
        )
        self.episode_length = int(self.manifest["episode_windows"]["episode_length"])
        self.num_devices = int(self.manifest["num_devices"])

    @staticmethod
    def _resolve_artifacts_dir(dataset_dir: Path) -> Path:
        dataset_manifest_path = dataset_dir / "manifest.json"
        if dataset_manifest_path.exists():
            with dataset_manifest_path.open("r", encoding="utf-8") as f:
                dataset_manifest = json.load(f)
            artifacts_path = (
                dataset_manifest.get("artifacts", {})
                .get("training_store", {})
                .get("path")
            )
            if artifacts_path:
                candidate = Path(artifacts_path)
                if not candidate.is_absolute():
                    candidate = dataset_dir / candidate
                return candidate.resolve()
        return (dataset_dir / "artifacts").resolve()

    def __len__(self) -> int:
        return int(self.episode_windows.shape[0])

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Episode index out of range: {index}")
        start_pos, end_pos = self.episode_windows[index]
        if int(end_pos - start_pos) != self.episode_length:
            raise ValueError(
                f"Episode window length mismatch at index {index}: "
                f"expected {self.episode_length}, got {int(end_pos - start_pos)}"
            )

        episode: dict[str, np.ndarray] = {}
        for signal_name in self.SIGNALS_WITH_DEVICE_AXIS:
            episode[signal_name] = np.asarray(
                self.signal_arrays[signal_name][start_pos:end_pos],
                dtype=np.float32,
            )
        temp_1d = np.asarray(
            self.signal_arrays["temperature"][start_pos:end_pos],
            dtype=np.float32,
        )
        episode["temperature"] = np.tile(temp_1d[:, None], (1, self.num_devices))
        return episode
