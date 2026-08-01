"""Save and load model checkpoints, training history, and metadata."""

import json
import math
import os
import re
import time
from typing import Any

import numpy as np
from flax import serialization


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _sanitize_tag(tag: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(tag).strip())
    return safe.strip("_") or "run"


def build_run_tag(
    network_name: str,
    num_agents: int,
    constraint_lrs: dict | None = None,
    artifact_tag: str | None = None,
) -> str:
    if artifact_tag is not None:
        cstr = f"_{_sanitize_tag(artifact_tag)}"
    else:
        active = "+".join(k for k, v in sorted((constraint_lrs or {}).items()) if v > 0)
        cstr = f"_{active}" if active else "_unconstrained"
    return f"{network_name}{cstr}_nagents{int(num_agents)}"


def build_artifact_stem(
    algorithm: str,
    action_type: str,
    run_tag: str,
    policy_variant: str | None = None,
) -> str:
    algorithm_label = str(algorithm).strip()
    if policy_variant:
        algorithm_label = f"{algorithm_label}_{str(policy_variant).strip()}"
    return f"rl_{algorithm_label}_{action_type}_{run_tag}"


def save_model(params, artifact_stem: str, output_dir: str, metadata: dict | None = None) -> tuple[str, str | None]:
    model_dir = _ensure_dir(os.path.join(output_dir, "checkpoints"))
    model_path = os.path.join(model_dir, f"{artifact_stem}.msgpack")
    with open(model_path, "wb") as f:
        f.write(serialization.to_bytes(params))

    metadata_path = None
    if metadata is not None:
        meta = dict(metadata)
        meta["artifact_stem"] = artifact_stem
        meta["saved_unix_time"] = float(time.time())
        metadata_path = os.path.join(model_dir, f"{artifact_stem}.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return model_path, metadata_path


def save_policy_payload(
    payload: bytes,
    artifact_stem: str,
    output_dir: str,
) -> str:
    """Write the current raw inference payload without re-serialising it."""
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("payload must be non-empty bytes.")
    model_dir = _ensure_dir(os.path.join(output_dir, "checkpoints"))
    model_path = os.path.join(model_dir, f"{artifact_stem}.msgpack")
    with open(model_path, "wb") as file:
        file.write(payload)
    return model_path


def load_policy_payload(model_path: str) -> bytes:
    """Read the current raw inference payload for an algorithm entry."""
    with open(model_path, "rb") as file:
        payload = file.read()
    if not payload:
        raise ValueError(f"Policy checkpoint is empty: {model_path}")
    return payload


def load_model(model_path: str, params_template):
    with open(model_path, "rb") as f:
        return serialization.from_bytes(params_template, f.read())


def select_validation_checkpoint(
    records: list[dict[str, Any]],
    *,
    metric: str,
    direction: str = "minimize",
) -> str:
    """Select a checkpoint from validation metrics without opening test data."""
    if not records:
        raise ValueError("records must contain at least one validation result.")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("direction must be exactly 'minimize' or 'maximize'.")

    candidates: list[tuple[float, str]] = []
    for record_index, record in enumerate(records):
        if record.get("split") != "validation":
            raise PermissionError(
                "Checkpoint selection accepts validation results only; "
                f"records[{record_index}].split={record.get('split')!r}."
            )
        checkpoint = record.get("checkpoint")
        metrics = record.get("metrics")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError(
                f"records[{record_index}].checkpoint must be a non-empty string."
            )
        if not isinstance(metrics, dict) or metric not in metrics:
            raise ValueError(
                f"records[{record_index}].metrics is missing {metric!r}."
            )
        value = float(metrics[metric])
        if not math.isfinite(value):
            raise ValueError(
                f"records[{record_index}].metrics[{metric!r}] must be finite."
            )
        candidates.append((value, checkpoint))

    if direction == "maximize":
        candidates = [(-value, checkpoint) for value, checkpoint in candidates]
    return min(candidates)[1]


def save_history(history: dict, artifact_stem: str, output_dir: str) -> str:
    results_dir = _ensure_dir(os.path.join(output_dir, "results"))
    path = os.path.join(results_dir, f"{artifact_stem}_history.npz")
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in history.items()})
    return path
