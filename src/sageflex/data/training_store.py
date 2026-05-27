from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from .providers import BaseEpisodeProvider, find_common_contiguous_blocks
from .validation.validator import load_and_preprocess_dataset


TRAINING_STORE_SCHEMA_VERSION = "training-store-0.1"
TRAINING_STORE_MANIFEST_NAME = "artifacts.manifest.json"
TRAINING_STORE_SCHEMA_PATH = (
    Path(__file__).resolve().parent
    / "validation"
    / "schemas"
    / "artifacts-manifest-v0.1.schema.json"
)

DEVICE_SIGNALS = ("import_price", "export_price", "demand", "solar")
SCALAR_SIGNALS = ("temperature",)
ALL_SIGNALS = DEVICE_SIGNALS + SCALAR_SIGNALS


@dataclass
class BuildTrainingStoreArgs:
    dataset_dir: Path
    test_prop: float = 0.2
    validation_prop: float = 0.0
    seed: int = 42
    verify_samples: int = 32
    output_dir: Path | None = None


def _load_artifacts_manifest_schema() -> dict[str, Any]:
    with TRAINING_STORE_SCHEMA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_artifacts_manifest(manifest: dict[str, Any]) -> None:
    """Validate the given manifest dict against the artifacts manifest schema.

    Raises ValueError if validation fails, with details about the first error encountered.

    Args:
        manifest: The manifest dictionary to validate.
    """
    validator = Draft202012Validator(_load_artifacts_manifest_schema())
    errors = sorted(validator.iter_errors(manifest), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        path = ".".join(str(p) for p in first.path) or "<root>"
        raise ValueError(f"Invalid artifacts manifest at [{path}]: {first.message}")


def load_and_validate_artifacts_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate an artifacts manifest from the given path.

    Args:
        manifest_path: Path to the artifacts manifest JSON file.
    Returns:
        The loaded manifest dictionary if valid.
    """
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    validate_artifacts_manifest(manifest)
    return manifest


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _normalize_index_for_storage(shared_index: pd.Index) -> np.ndarray:
    if isinstance(shared_index, pd.DatetimeIndex):
        dt = shared_index
        if dt.tz is not None:
            dt = dt.tz_convert("UTC").tz_localize(None)
        return dt.to_numpy(dtype="datetime64[ns]")
    return pd.Index(
        pd.to_numeric(shared_index, errors="raise").astype(np.int64)
    ).to_numpy()


def _build_wide_signal_frames(
    signal_dfs: dict[str, pd.DataFrame], time_axis_type: str
) -> dict[str, pd.DataFrame]:
    """Convert preprocessed signal DataFrames into a consistent "wide" format with normalized time index.

    Args:
        signal_dfs: Dictionary mapping signal names to their preprocessed DataFrames.
        time_axis_type: The type of the time axis, used for normalization.
    Returns:
        A dictionary mapping signal names to their "wide" DataFrames, indexed by normalized time and with device columns as needed.
    """
    wide: dict[str, pd.DataFrame] = {}
    for signal_name in ALL_SIGNALS:
        if signal_name not in signal_dfs:
            raise ValueError(
                f"Required signal [{signal_name}] missing after preprocessing."
            )
        df = signal_dfs[signal_name].copy()

        normalized_time = BaseEpisodeProvider.normalize_time_index(
            pd.Index(df["time"]), time_axis_type=time_axis_type
        )
        df = df.drop(columns=["time"])
        df.index = normalized_time

        if signal_name in DEVICE_SIGNALS:
            if "device_id" not in df.columns:
                raise ValueError(
                    f"Signal [{signal_name}] is missing canonical column [device_id]."
                )
            value_col = [c for c in df.columns if c != "device_id"]
            if len(value_col) != 1:
                raise ValueError(
                    f"Signal [{signal_name}] must have exactly one value column, got {value_col}."
                )
            wide_df = df.pivot(columns="device_id", values=value_col[0])
        else:
            value_col = [c for c in df.columns if c != "device_id"]
            if len(value_col) != 1:
                raise ValueError(
                    f"Signal [{signal_name}] must have exactly one value column, got {value_col}."
                )
            wide_df = df[[value_col[0]]].rename(columns={value_col[0]: signal_name})

        wide[signal_name] = wide_df.sort_index()

    return wide


def _resolve_device_ids(wide_frames: dict[str, pd.DataFrame]) -> list[str]:
    first = wide_frames["import_price"]
    device_ids = [str(c) for c in first.columns]
    if not device_ids:
        raise ValueError("No device IDs found in [import_price] signal.")
    for signal_name in DEVICE_SIGNALS[1:]:
        cols = [str(c) for c in wide_frames[signal_name].columns]
        if cols != device_ids:
            raise ValueError(
                f"Device ID mismatch in signal [{signal_name}]. Expected {device_ids}, got {cols}."
            )
    return device_ids


def _build_signal_arrays(
    *,
    wide_frames: dict[str, pd.DataFrame],
    shared_index: pd.Index,
    device_ids: list[str],
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for signal_name in DEVICE_SIGNALS:
        values = (
            wide_frames[signal_name]
            .loc[shared_index, device_ids]
            .to_numpy(dtype=np.float32)
        )
        arrays[signal_name] = np.ascontiguousarray(values, dtype=np.float32)

    temp_values = (
        wide_frames["temperature"]
        .loc[shared_index, "temperature"]
        .to_numpy(dtype=np.float32)
    )
    arrays["temperature"] = np.ascontiguousarray(temp_values, dtype=np.float32)
    return arrays


def _compute_normalization_stats(
    *,
    signal_arrays: dict[str, np.ndarray],
    split_blocks: dict[str, np.ndarray],
    episode_windows: np.ndarray,
    num_devices: int,
) -> dict[str, np.ndarray]:
    """Compute min/max normalization stats for each signal, separately for each data split.

    For device-level signals, compute per-device min/max across all episodes in the split.
    For scalar signals, compute overall min/max across all episodes in the split.

    Args:
        signal_arrays: Dictionary mapping signal names to their 2D numpy arrays (time x device or time).
        split_blocks: Dictionary mapping split names to arrays of episode block indices belonging to that split.
        episode_windows: Array of shape (num_episode_blocks, 2) with start/end indices of each episode block in the shared time index.
        num_devices: The number of devices (columns) in the device-level signal arrays.
    Returns:
        A dictionary mapping stat names (e.g. "train.import_price_min") to their corresponding numpy arrays of shape (num_devices,)
        for device-level signals or () for scalar signals.
    """
    stats: dict[str, np.ndarray] = {}
    for split in ("train", "test", "validation"):
        block_ids = split_blocks[split]
        if block_ids.size == 0:
            zeros = np.zeros((num_devices,), dtype=np.float32)
            ones = np.ones((num_devices,), dtype=np.float32)
            stats[f"{split}.import_price_min"] = zeros.copy()
            stats[f"{split}.import_price_max"] = ones.copy()
            stats[f"{split}.export_price_min"] = zeros.copy()
            stats[f"{split}.export_price_max"] = ones.copy()
            stats[f"{split}.net_demand_min"] = zeros.copy()
            stats[f"{split}.net_demand_max"] = ones.copy()
            stats[f"{split}.outdoor_temp_min"] = zeros.copy()
            stats[f"{split}.outdoor_temp_max"] = ones.copy()
            continue

        imp_min = np.full((num_devices,), np.inf, dtype=np.float32)
        imp_max = np.full((num_devices,), -np.inf, dtype=np.float32)
        exp_min = np.full((num_devices,), np.inf, dtype=np.float32)
        exp_max = np.full((num_devices,), -np.inf, dtype=np.float32)
        net_min = np.full((num_devices,), np.inf, dtype=np.float32)
        net_max = np.full((num_devices,), -np.inf, dtype=np.float32)
        temp_min = np.full((num_devices,), np.inf, dtype=np.float32)
        temp_max = np.full((num_devices,), -np.inf, dtype=np.float32)

        for block_id in block_ids:
            start_pos, end_pos = episode_windows[int(block_id)]
            imp = signal_arrays["import_price"][start_pos:end_pos].T
            exp = signal_arrays["export_price"][start_pos:end_pos].T
            dem = signal_arrays["demand"][start_pos:end_pos].T
            sol = signal_arrays["solar"][start_pos:end_pos].T
            net = dem - sol
            temp_1d = signal_arrays["temperature"][start_pos:end_pos]
            temp = np.tile(temp_1d[None, :], (num_devices, 1))

            imp_min = np.minimum(imp_min, imp.min(axis=1))
            imp_max = np.maximum(imp_max, imp.max(axis=1))
            exp_min = np.minimum(exp_min, exp.min(axis=1))
            exp_max = np.maximum(exp_max, exp.max(axis=1))
            net_min = np.minimum(net_min, net.min(axis=1))
            net_max = np.maximum(net_max, net.max(axis=1))
            temp_min = np.minimum(temp_min, temp.min(axis=1))
            temp_max = np.maximum(temp_max, temp.max(axis=1))

        stats[f"{split}.import_price_min"] = imp_min
        stats[f"{split}.import_price_max"] = imp_max
        stats[f"{split}.export_price_min"] = exp_min
        stats[f"{split}.export_price_max"] = exp_max
        stats[f"{split}.net_demand_min"] = net_min
        stats[f"{split}.net_demand_max"] = net_max
        stats[f"{split}.outdoor_temp_min"] = temp_min
        stats[f"{split}.outdoor_temp_max"] = temp_max
    return stats


def _verify_integrity(
    *,
    signal_arrays: dict[str, np.ndarray],
    wide_frames: dict[str, pd.DataFrame],
    shared_index: pd.Index,
    device_ids: list[str],
    samples_per_signal: int,
    seed: int,
) -> None:
    """Perform random sampling checks to verify integrity of the signal arrays against the source DataFrames.

    For each signal, randomly sample a number of (time, device) pairs (or just time for scalar signals) and compare
    the values in the arrays to the corresponding values in the DataFrames, allowing for small numerical tolerance.

    Args:
        signal_arrays: Dictionary mapping signal names to their 2D numpy arrays (time x device or time).
        wide_frames: Dictionary mapping signal names to their wide DataFrames, indexed by shared time and with device columns as needed.
        shared_index: The shared time index used for the arrays and DataFrames.
        device_ids: List of device IDs corresponding to the columns in the device-level signal arrays and DataFrames.
        samples_per_signal: The number of random samples to check for each signal.
        seed: Random seed for reproducibility of the sampling.
    """
    rng = np.random.default_rng(seed)
    t_count = len(shared_index)
    d_count = len(device_ids)

    for signal_name in DEVICE_SIGNALS:
        samples = min(samples_per_signal, t_count * d_count)
        for _ in range(samples):
            t = int(rng.integers(0, t_count))
            d = int(rng.integers(0, d_count))
            expected = np.float32(
                wide_frames[signal_name].loc[shared_index[t], device_ids[d]]
            )
            actual = np.float32(signal_arrays[signal_name][t, d])
            if not np.isclose(actual, expected, rtol=1e-6, atol=1e-6):
                raise ValueError(
                    f"Integrity check failed for [{signal_name}] at t={t}, d={d}: "
                    f"expected {expected}, got {actual}"
                )

    samples = min(samples_per_signal, t_count)
    for _ in range(samples):
        t = int(rng.integers(0, t_count))
        expected = np.float32(
            wide_frames["temperature"].loc[shared_index[t], "temperature"]
        )
        actual = np.float32(signal_arrays["temperature"][t])
        if not np.isclose(actual, expected, rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"Integrity check failed for [temperature] at t={t}: expected {expected}, got {actual}"
            )


def build_training_store(args: BuildTrainingStoreArgs) -> Path:
    """Build training-store artifacts from a canonical SAGEflex dataset.

    Args:
        args: BuildTrainingStoreArgs dataclass instance containing build configuration.
    Returns:
        Path to the directory containing the built training-store artifacts.
    """
    dataset_dir = args.dataset_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else dataset_dir / "artifacts"
    )

    manifest, signal_dfs, report = load_and_preprocess_dataset(dataset_dir)
    if manifest is None:
        raise ValueError(f"Failed to load manifest from [{dataset_dir}].")
    if not report.ok:
        raise ValueError(f"Dataset validation/preprocessing failed: {report.errors}")

    time_axis_type, cadence = BaseEpisodeProvider.resolve_time_axis_type_and_cadence(
        manifest
    )
    episode_length = int(manifest["episode_length"])

    wide_frames = _build_wide_signal_frames(signal_dfs, time_axis_type)
    device_ids = _resolve_device_ids(wide_frames)

    shared_index, contiguous_blocks = find_common_contiguous_blocks(
        time_cols=[wide_frames[s].index for s in ALL_SIGNALS],
        cadence=cadence,
        min_episode_length=episode_length,
    )
    episode_blocks = BaseEpisodeProvider.build_fixed_length_episode_blocks(
        contiguous_blocks, episode_length
    )
    if len(episode_blocks) == 0:
        raise ValueError(
            "No fixed-length episode windows found for requested episode length."
        )

    signal_arrays = _build_signal_arrays(
        wide_frames=wide_frames,
        shared_index=shared_index,
        device_ids=device_ids,
    )
    _verify_integrity(
        signal_arrays=signal_arrays,
        wide_frames=wide_frames,
        shared_index=shared_index,
        device_ids=device_ids,
        samples_per_signal=int(args.verify_samples),
        seed=int(args.seed),
    )

    split_blocks = BaseEpisodeProvider.build_split_epoch_blocks(
        num_episode_blocks=len(episode_blocks),
        test_prop=float(args.test_prop),
        validation_prop=float(args.validation_prop),
        rng=np.random.default_rng(int(args.seed)),
    )
    episode_windows = np.asarray(episode_blocks, dtype=np.int64)
    stats = _compute_normalization_stats(
        signal_arrays=signal_arrays,
        split_blocks=split_blocks,
        episode_windows=episode_windows,
        num_devices=len(device_ids),
    )

    signals_dir = output_dir / "signals"
    index_dir = output_dir / "index"
    stats_dir = output_dir / "stats"
    _ensure_dir(signals_dir)
    _ensure_dir(index_dir)
    _ensure_dir(stats_dir)

    for signal_name, arr in signal_arrays.items():
        np.save(signals_dir / f"{signal_name}.npy", arr)
    shared_time_index_arr = _normalize_index_for_storage(shared_index)
    np.save(index_dir / "shared_time_index.npy", shared_time_index_arr)
    np.save(index_dir / "episode_windows.npy", episode_windows)
    np.savez(stats_dir / "normalization_stats.npz", **stats)

    source_manifest_path = dataset_dir / "manifest.json"
    created_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest_out = {
        "schema_version": TRAINING_STORE_SCHEMA_VERSION,
        "dataset_id": manifest.get("dataset_id"),
        "source_manifest_sha256": _sha256_file(source_manifest_path),
        "created_utc": created_utc,
        "time_axis": manifest["time_axis"],
        "signals": {
            signal: {
                "path": f"signals/{signal}.npy",
                "dtype": str(signal_arrays[signal].dtype),
                "shape": list(signal_arrays[signal].shape),
            }
            for signal in ALL_SIGNALS
        },
        "shared_time_index": {
            "path": "index/shared_time_index.npy",
            "dtype": str(shared_time_index_arr.dtype),
            "length": int(shared_time_index_arr.shape[0]),
        },
        "episode_windows": {
            "path": "index/episode_windows.npy",
            "dtype": str(episode_windows.dtype),
            "count": int(episode_windows.shape[0]),
            "episode_length": int(episode_length),
        },
        "num_devices": int(len(device_ids)),
        "device_ids": device_ids,
        "num_timesteps": int(shared_time_index_arr.shape[0]),
        "normalization_stats": {
            "path": "stats/normalization_stats.npz",
            "keys": sorted(stats.keys()),
        },
        "build_config": {
            "test_prop": float(args.test_prop),
            "validation_prop": float(args.validation_prop),
            "seed": int(args.seed),
            "verify_samples": int(args.verify_samples),
            "converter_schema_version": TRAINING_STORE_SCHEMA_VERSION,
        },
    }
    validate_artifacts_manifest(manifest_out)

    manifest_out_path = output_dir / TRAINING_STORE_MANIFEST_NAME
    with manifest_out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest_out, f, indent=2)
        f.write("\n")

    return output_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build SAGEflex training-store artifact from canonical validated dataset."
    )
    parser.add_argument("dataset_dir", type=Path, help="Path to dataset directory.")
    parser.add_argument(
        "--test-prop",
        type=float,
        default=0.2,
        help="Proportion of episode windows reserved for test split.",
    )
    parser.add_argument(
        "--validation-prop",
        type=float,
        default=0.0,
        help="Proportion of episode windows reserved for validation split.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split RNG seed.")
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=32,
        help="Random sample checks per signal for value integrity.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory. Defaults to dataset_dir/artifacts",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    ns = parser.parse_args()
    output_dir = build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=ns.dataset_dir,
            test_prop=ns.test_prop,
            validation_prop=ns.validation_prop,
            seed=ns.seed,
            verify_samples=ns.verify_samples,
            output_dir=ns.output_dir,
        )
    )
    print(f"Training-store written to: {output_dir}")


if __name__ == "__main__":
    main()
