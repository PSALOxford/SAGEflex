"""One manifest and chronological split for both benchmark implementations."""

import csv
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

VALIDATION_FRACTION = TEST_FRACTION = 0.25
EPISODE_LENGTH = 96


@lru_cache(maxsize=4)
def data_protocol(data_directory):
    """Describe the shared profiles without importing JAX in EPyMARL."""
    root = Path(data_directory).resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    groups = {name: manifest["groups"][name] for name in ("agent", "demand", "solar")}
    if "distribution_demand" in manifest["groups"]:
        groups["distribution_demand"] = manifest["groups"]["distribution_demand"]
    sources = {}
    checksums = {"manifest.json": hashlib.sha256(manifest_bytes).hexdigest()}
    for name, group in groups.items():
        path = root / group["file"]
        with path.open("rb") as stream:
            checksums[group["file"]] = hashlib.file_digest(stream, "sha256").hexdigest()
        with path.open() as stream:
            counts = Counter(row[group["id_column"]] for row in csv.DictReader(stream))
        sources[name] = sorted(counts)[0]
        if name == "agent":
            # time_idx is a label; nonzero starts and steps do not add samples.
            episode_count = counts[sources[name]] // EPISODE_LENGTH
    held_out = int(episode_count * TEST_FRACTION)
    train_end = episode_count - 2 * held_out
    protocol = {
        "version": "shared-chronological-v3",
        "source_ids": sources,
        "groups": groups,
        "time_axis": manifest["time_axis"],
        "source_sha256": checksums,
        "episode_length": EPISODE_LENGTH,
        "splits": {
            "train": list(range(train_end)),
            "validation": list(range(train_end, train_end + held_out)),
            "test": list(range(train_end + held_out, episode_count)),
        },
        "normalization": "Fit tariff and per-meter net-demand extrema on train rows only.",
    }
    protocol["sha256"] = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return protocol


def configure_data(data_path, output):
    """Bind the same verified data subpath to both subprocess environments."""
    root = Path(__file__).resolve().parents[2] / "data"
    directory = (root / data_path).resolve()
    os.environ["SAGEFLEX_BENCHMARK_DATA"] = str(directory)
    protocol = data_protocol(str(directory))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "data-protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def configured_data_subpath():
    root = Path(__file__).resolve().parents[2] / "data"
    return str(Path(os.environ["SAGEFLEX_BENCHMARK_DATA"]).relative_to(root))


def configured_protocol_hash():
    return data_protocol(os.environ["SAGEFLEX_BENCHMARK_DATA"])["sha256"]
