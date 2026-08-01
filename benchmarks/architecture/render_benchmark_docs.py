#!/usr/bin/env python3
"""Render benchmark documentation from measured schema-v0.2 JSON records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath
import shlex
import subprocess
from typing import Any

from benchmark_runtime import (
    SCHEMA_VERSION,
    _command_output_path,
    _metrics_from_evidence,
    _portable_dataset_digest,
    validate_document,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTATION_OUTPUT = REPOSITORY_ROOT / "docs" / "benchmarks.md"


def _git_file_at_commit(commit: str, relative_path: str) -> bytes:
    commit_check = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "cat-file",
            "-e",
            f"{commit}^{{commit}}",
        ],
        check=False,
        capture_output=True,
    )
    if commit_check.returncode != 0:
        raise ValueError(f"Benchmark source commit is unavailable locally: {commit}")
    tree_entry = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "ls-tree",
            commit,
            "--",
            relative_path,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    fields = tree_entry.stdout.split(maxsplit=3)
    if (
        tree_entry.returncode != 0
        or len(fields) != 4
        or fields[0] not in {"100644", "100755"}
        or fields[1] != "blob"
    ):
        raise ValueError(
            "Benchmark source commit does not contain a regular tracked file: "
            f"{relative_path}"
        )
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "show", f"{commit}:{relative_path}"],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(
            f"Benchmark source commit does not contain {relative_path}: {commit}"
        )
    return result.stdout


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"Dataset manifest repeats JSON key {key!r}.")
        document[key] = value
    return document


def _verify_repository_dataset(record: dict[str, Any], commit: str) -> None:
    evidence = record["run_bundle_evidence"]
    file_records = evidence["dataset_files"]
    payloads: list[tuple[str, bytes]] = []
    for item in file_records:
        payload = _git_file_at_commit(commit, item["path"])
        if len(payload) != item["size"]:
            raise ValueError(
                f"Dataset source size disagrees with Git: {item['path']}"
            )
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(
                f"Dataset source hash disagrees with Git: {item['path']}"
            )
        payloads.append((item["label"], payload))

    try:
        manifest = json.loads(
            payloads[0][1].decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Tracked profile manifest is not valid UTF-8 JSON.") from error
    if not isinstance(manifest, dict):
        raise ValueError("Tracked profile manifest must be a JSON object.")
    if manifest.get("schema_version") != "0.2.0":
        raise ValueError("Tracked profile manifest must use schema version 0.2.0.")
    dataset = evidence["dataset"]["dataset"]
    if manifest.get("dataset_id") != dataset["release_id"]:
        raise ValueError("Tracked manifest dataset ID disagrees with RunBundle.")
    groups = manifest.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("Tracked profile manifest groups must be an object.")

    manifest_path = PurePosixPath(file_records[0]["path"])
    if manifest_path.name != "manifest.json":
        raise ValueError("Dataset evidence must identify manifest.json first.")
    if dataset.get("local_path") != manifest_path.parent.as_posix():
        raise ValueError(
            "Embedded dataset local_path must identify the tracked manifest directory."
        )
    for item in file_records[1:]:
        group = groups.get(item["label"])
        if not isinstance(group, dict):
            raise ValueError(
                f"Tracked manifest is missing dataset group {item['label']!r}."
            )
        filename = group.get("file")
        if not isinstance(filename, str) or not filename or "\\" in filename:
            raise ValueError(
                f"Tracked manifest has an invalid file for {item['label']!r}."
            )
        relative_file = PurePosixPath(filename)
        if relative_file.is_absolute() or ".." in relative_file.parts:
            raise ValueError(
                f"Tracked manifest file leaves its dataset: {filename!r}."
            )
        expected_path = str(manifest_path.parent / relative_file)
        if item["path"] != expected_path:
            raise ValueError(
                f"Dataset evidence path disagrees with manifest: {item['path']}"
            )

    digest = _portable_dataset_digest(payloads)
    if digest != dataset["content_digest"]:
        raise ValueError("Tracked dataset bytes disagree with RunBundle digest.")


def _verify_recorded_source(path: Path, record: dict[str, Any]) -> None:
    output_path = (REPOSITORY_ROOT / _command_output_path(record["command"])).resolve()
    if output_path != path:
        raise ValueError(
            "Benchmark replay output does not match its evidence path: "
            f"{path}"
        )
    evidence = record["run_bundle_evidence"]
    runtime = evidence["metadata"]["runtime"]
    source = evidence["source"]["source"]
    measurement = evidence["measurement"]
    commit = source["commit"]
    lock_payload = _git_file_at_commit(commit, "uv.lock")
    if hashlib.sha256(lock_payload).hexdigest() != runtime["lockfile"]["sha256"]:
        raise ValueError(f"Benchmark lock hash does not match {commit}:uv.lock")
    config_payload = _git_file_at_commit(commit, measurement["config_path"])
    if hashlib.sha256(config_payload).hexdigest() != source["captured_files"][
        "config.py"
    ]:
        raise ValueError(
            "Benchmark config hash does not match its source commit: "
            f"{measurement['config_path']}"
        )
    _verify_repository_dataset(record, commit)


def _load_runtime_records(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    records: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        resolved = path.resolve()
        try:
            resolved.relative_to(REPOSITORY_ROOT)
        except ValueError as error:
            raise ValueError(
                f"Benchmark evidence must be inside the repository: {path}"
            ) from error
        document = json.loads(resolved.read_text(encoding="utf-8"))
        validate_document(document)
        if document["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"Benchmark docs require {SCHEMA_VERSION!r}, found "
                f"{document['schema_version']!r} in {path}."
            )
        for record in document["records"]:
            if record["kind"] != "runtime":
                continue
            evidence = record["run_bundle_evidence"]
            source = evidence["source"]["source"]
            runtime = evidence["metadata"]["runtime"]
            if source["dirty"]:
                raise ValueError(f"Benchmark docs reject dirty evidence: {path}")
            if runtime["lockfile"]["installed_deviations"]:
                raise ValueError(
                    f"Benchmark docs reject lockfile deviations: {path}"
                )
            _verify_recorded_source(resolved, record)
            records.append((resolved, record))
    if not records:
        raise ValueError("At least one schema-v0.2 runtime record is required.")
    commits = {
        record["run_bundle_evidence"]["source"]["source"]["commit"]
        for _, record in records
    }
    if len(commits) != 1:
        raise ValueError("One benchmark page cannot mix source commits.")
    lock_hashes = {
        record["run_bundle_evidence"]["metadata"]["runtime"]["lockfile"][
            "sha256"
        ]
        for _, record in records
    }
    if len(lock_hashes) != 1:
        raise ValueError("One benchmark page cannot mix lockfile identities.")
    accelerator_extras = [record["accelerator_extra"] for _, record in records]
    if len(accelerator_extras) != 2 or set(accelerator_extras) != {None, "cuda12"}:
        raise ValueError(
            "Benchmark docs require exactly one CPU and one CUDA runtime record."
        )
    return records


def _markdown_text(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _memory_text(metrics: dict[str, Any]) -> str:
    rss = f"RSS {metrics['peak_rss_kib']:,} KiB"
    gpu_memory = metrics["gpu_memory"]
    if gpu_memory["status"] == "measured":
        device = f"device {gpu_memory['peak_bytes_in_use']:,} B"
    else:
        device = f"device unavailable ({gpu_memory['reason']})"
    return (
        f"{rss}; {device}; host profiles {metrics['host_compact_bytes']:,} B; "
        f"episode batch {metrics['accelerator_batch_bytes']:,} B"
    )


def _runtime_versions(runtime: dict[str, Any]) -> str:
    packages = runtime["packages"]
    versions = [
        f"Python {runtime['python']}",
        f"SAGEflex {packages['sageflex']}",
        f"JAX {packages['jax']}",
        f"jaxlib {packages['jaxlib']}",
        f"NumPy {packages['numpy']}",
        f"Flax {packages['flax']}",
        f"Grain {packages['grain']}",
        f"Optax {packages['optax']}",
    ]
    versions.extend(
        f"{name} {version}"
        for name, version in sorted(runtime["accelerator_packages"].items())
    )
    return "; ".join(versions)


def _hardware_text(record: dict[str, Any]) -> str:
    evidence = record["run_bundle_evidence"]
    machine = evidence["measurement"]["machine"]
    runtime = evidence["metadata"]["runtime"]
    accelerator = machine["accelerator"]
    platform_version = runtime["jax"]["platform_version"]
    driver = runtime["accelerator_driver"]
    driver_text = (
        f"driver {driver['version']}"
        if driver["version"] is not None
        else f"driver unavailable ({driver['reason']})"
    )
    return (
        f"{accelerator['name']} ({accelerator['backend']}); {driver_text}; "
        f"{platform_version}; CPU {machine['cpu']}; "
        f"{machine['platform']}"
    )


def _workload_shape(metrics: dict[str, Any]) -> str:
    return (
        f"updates={metrics['updates']}; B={metrics['episodes_per_batch']}; "
        f"T={metrics['episode_steps_per_update']}; "
        f"steps={metrics['environment_steps']:,}; profile cache=cold; "
        f"storage={metrics['data_storage']}"
    )


def render_markdown(records: list[tuple[Path, dict[str, Any]]]) -> str:
    """Render every displayed value from self-consistent RunBundle evidence."""
    lines = [
        "# Reproducible performance benchmarks",
        "",
        "<!-- Generated by benchmarks/architecture/render_benchmark_docs.py. -->",
        "",
        (
            "Every row below comes from a clean, isolated, lock-constrained "
            "schema-v0.2 JSON record. Compile time measures the first compiled "
            "update after the first Grain batch has been fetched; it includes "
            "transfer and execution. Steady time includes subsequent Grain batch "
            "retrieval, transfer, and learner execution, but excludes validation "
            "and artifact publication. Wall time includes environment/data "
            "construction, compilation, training, validation, and local artifact "
            "writes; it excludes outer `uv` setup. Profile data uses an isolated "
            "cold cache, so source validation and cache publication are included "
            "in wall time without touching the user cache. Peak RSS is process "
            "memory and peak device allocation is reported by JAX. "
            "The linked JSON files retain all unrounded values. Their canonical "
            "hashes prove internal self-consistency, not a digital signature or "
            "third-party attestation."
        ),
        "",
        "| Workload | Updates / batch / horizon | Hardware/runtime | Versions | "
        "Commit | Compile (s) | Steady (s) | Wall (s) | Environment steps/s | "
        "Peak memory | Evidence |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for path, record in records:
        evidence = record["run_bundle_evidence"]
        measurement = evidence["measurement"]
        runtime = evidence["metadata"]["runtime"]
        source = evidence["source"]["source"]
        metrics = _metrics_from_evidence(evidence)
        relative_path = path.relative_to(REPOSITORY_ROOT).as_posix()
        cells = (
            measurement["label"],
            _workload_shape(metrics),
            _hardware_text(record),
            _runtime_versions(runtime),
            source["commit"],
            f"{metrics['jit_seconds']:.6f}",
            f"{metrics['steady_state_seconds']:.6f}",
            f"{metrics['wall_seconds']:.6f}",
            f"{metrics['environment_steps_per_second']:.6f}",
            _memory_text(metrics),
            f"[JSON](../{relative_path})",
        )
        lines.append("| " + " | ".join(map(_markdown_text, cells)) + " |")

    lines.extend(
        [
            "",
            "## Exact replay commands",
            "",
            (
                "Commands are rendered directly from each record's ordered "
                "`command` argument vector. Run them from the recorded source commit."
            ),
            "",
        ]
    )
    for index, (path, record) in enumerate(records, start=1):
        label = record["run_bundle_evidence"]["measurement"]["label"]
        relative_path = path.relative_to(REPOSITORY_ROOT).as_posix()
        lines.extend(
            [
                f"### {index}. {label}",
                "",
                f"Evidence: [`{relative_path}`](../{relative_path})",
                "",
                "```bash",
                shlex.join(record["command"]),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render benchmark Markdown from strict measured JSON records."
    )
    parser.add_argument("baselines", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def _repository_output(path: Path) -> Path:
    resolved = path.resolve()
    if resolved != DOCUMENTATION_OUTPUT:
        raise ValueError(
            "Benchmark documentation output must be docs/benchmarks.md."
        )
    if not resolved.parent.is_dir():
        raise FileNotFoundError(
            f"Benchmark documentation parent does not exist: {resolved.parent}"
        )
    return resolved


def main() -> None:
    args = _build_parser().parse_args()
    records = _load_runtime_records(args.baselines)
    output = _repository_output(args.output)
    output.write_text(render_markdown(records), encoding="utf-8")


if __name__ == "__main__":
    main()
