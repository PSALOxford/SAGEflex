#!/usr/bin/env python3
"""Standalone dataset validator for SAGEflex multi-file manifest uploads."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from sageflex.data.dependencies import resolve_block_signal_requirements
from sageflex.data.validation.preprocessing import apply_preprocessing_pipeline
from sageflex.data.validation.schema_versions import (
    SUPPORTED_SCHEMA_VERSIONS,
    is_supported_schema_version,
)


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    @property
    def ok(self) -> bool:
        return not self.errors


SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
MANIFEST_SCHEMA_FILE = "dataset-manifest-v0.1.schema.json"
DEFAULT_MANIFEST_FILE = "default-manifest-v0.1.json"

SIGNAL_CONFIG = {
    "import_price": {
        "schema": "import-price-v0.1.schema.json",
        "mapping_keys": {
            "time": "time_col",
            "device_id": "device_id_col",
            "import_price": "import_price_col",
        },
        "numeric_columns": ["import_price"],
    },
    "export_price": {
        "schema": "export-price-v0.1.schema.json",
        "mapping_keys": {
            "time": "time_col",
            "device_id": "device_id_col",
            "export_price": "export_price_col",
        },
        "numeric_columns": ["export_price"],
    },
    "demand": {
        "schema": "demand-v0.1.schema.json",
        "mapping_keys": {
            "time": "time_col",
            "device_id": "device_id_col",
            "demand": "demand_col",
        },
        "numeric_columns": ["demand"],
    },
    "solar": {
        "schema": "solar-v0.1.schema.json",
        "mapping_keys": {
            "time": "time_col",
            "device_id": "device_id_col",
            "solar": "solar_col",
        },
        "numeric_columns": ["solar"],
    },
    "temperature": {
        "schema": "temperature-v0.1.schema.json",
        "mapping_keys": {
            "time": "time_col",
            "device_id": "device_id_col",  # optional for temperature (site-level)
            "outdoor_temp": "temperature_col",
        },
        "numeric_columns": ["outdoor_temp"],
    },
}

SIGNAL_TO_DATASET_SIGNAL = {
    "import_price": "import_price",
    "export_price": "export_price",
    "demand": "demand",
    "solar": "solar",
    "outdoor_temp": "temperature",
}


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_python_config_dict(config_path: Path) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location(
        "sageflex_validation_cfg", config_path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load config module from [{config_path}]")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = getattr(module, "config", None)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Config file [{config_path}] must define a dict variable named `config`."
        )
    return cfg


@lru_cache(maxsize=1)
def _build_schema_registry() -> Registry:
    pairs: list[tuple[str, Resource]] = []
    for schema_file in sorted(SCHEMA_DIR.glob("*.json")):
        contents = _load_json(schema_file)
        schema_id = contents.get("$id")
        if not isinstance(schema_id, str) or not schema_id:
            raise ValueError(
                f"Schema file [{schema_file.name}] is missing required string $id"
            )
        resource = Resource.from_contents(contents, default_specification=DRAFT202012)
        pairs.append((schema_id, resource))
    return Registry().with_resources(pairs)


def _build_validator(schema_path: Path) -> Draft202012Validator:
    schema = _load_json(schema_path)
    return Draft202012Validator(
        schema, registry=_build_schema_registry(), format_checker=FormatChecker()
    )


def validate_manifest_schema(
    manifest: dict[str, Any], report: ValidationReport
) -> None:
    validator = _build_validator(SCHEMA_DIR / MANIFEST_SCHEMA_FILE)
    for err in validator.iter_errors(manifest):
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        report.add_error(f"Manifest schema error at [{path}]: {err.message}")
    report.manifest = manifest


def _parse_datetime(value: Any, timezone: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    return ts.tz_convert(timezone)


def _parse_index(value: Any) -> int:
    num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(num):
        raise ValueError("not a numeric index")
    if isinstance(num, float) and not float(num).is_integer():
        raise ValueError("index must be an integer value")
    idx = int(num)
    if idx < 0:
        raise ValueError("index must be >= 0")
    return idx


def _canonicalize_signal_df(
    dataset_dir: Path,
    signal_name: str,
    manifest: dict[str, Any],
    report: ValidationReport,
) -> pd.DataFrame | None:
    files: dict[str, str] = manifest.get("files", {})
    mappings: dict[str, dict[str, str]] = manifest.get("signal_mappings", {})

    file_name = files.get(signal_name)
    if not file_name:
        report.add_error(
            f"Missing file entry for signal [{signal_name}] in manifest.files"
        )
        return None

    csv_path = dataset_dir / file_name
    if not csv_path.exists():
        report.add_error(f"Missing CSV file [{file_name}] for signal [{signal_name}]")
        return None

    try:
        raw_df = pd.read_csv(csv_path)
    except Exception as exc:
        report.add_error(f"Could not read CSV [{file_name}]: {exc}")
        return None

    if raw_df.empty:
        report.add_error(f"CSV file [{file_name}] is empty")
        return None

    signal_mapping = mappings.get(signal_name, {})
    if not isinstance(signal_mapping, dict):
        report.add_error(f"signal_mappings[{signal_name}] must be an object")
        return None

    rename_map: dict[str, str] = {}
    for canonical_col, mapping_key in SIGNAL_CONFIG[signal_name][
        "mapping_keys"
    ].items():
        src_col = signal_mapping.get(mapping_key)
        if src_col is None:
            if signal_name == "temperature" and mapping_key == "device_id_col":
                continue
            report.add_error(
                f"Missing mapping key [{mapping_key}] in signal_mappings[{signal_name}]"
            )
            continue
        if src_col not in raw_df.columns:
            report.add_error(
                f"Missing column [{src_col}] in file [{file_name}] for mapping key [{mapping_key}]"
            )
            continue
        rename_map[src_col] = canonical_col

    required_canonical = {"time", *SIGNAL_CONFIG[signal_name]["numeric_columns"]}
    if signal_name != "temperature":
        required_canonical.add("device_id")

    canonical_df = raw_df.rename(columns=rename_map)
    missing_canonical = [c for c in required_canonical if c not in canonical_df.columns]
    if missing_canonical:
        report.add_error(
            f"Canonical columns missing after mapping for signal [{signal_name}] in file [{file_name}]: {missing_canonical}"
        )
        return None

    keep_cols = ["time"]
    if "device_id" in canonical_df.columns:
        keep_cols.append("device_id")
    keep_cols.extend(SIGNAL_CONFIG[signal_name]["numeric_columns"])
    canonical_df = canonical_df[keep_cols].copy()

    canonical_df.attrs["file_name"] = file_name
    return canonical_df


def _validate_rows_against_schema(
    signal_name: str,
    df: pd.DataFrame,
    report: ValidationReport,
) -> None:
    validator = _build_validator(SCHEMA_DIR / SIGNAL_CONFIG[signal_name]["schema"])
    file_name = str(df.attrs.get("file_name", f"{signal_name}.csv"))

    for ridx, row in df.iterrows():
        row_dict = row.to_dict()
        for err in validator.iter_errors(row_dict):
            path = ".".join(str(p) for p in err.absolute_path) or "<row>"
            report.add_error(
                f"Schema error in file [{file_name}] signal [{signal_name}] row [{ridx}] at [{path}]: {err.message}"
            )


def _coerce_time_axis(
    signal_name: str,
    df: pd.DataFrame,
    time_axis_type: str,
    timezone: str | None,
    report: ValidationReport,
) -> None:
    file_name = str(df.attrs.get("file_name", f"{signal_name}.csv"))

    if time_axis_type == "datetime":
        if timezone is None:
            report.add_error("timezone is required for datetime axis")
            df["time_parsed"] = pd.Series([pd.NaT] * len(df), index=df.index)
            return

        parsed = pd.to_datetime(df["time"], errors="coerce")
        bad_idx = parsed[parsed.isna()].index.tolist()
        for ridx in bad_idx:
            report.add_error(
                f"Time parse error in file [{file_name}] row [{ridx}] value [{df.at[ridx, 'time']}]: could not parse datetime"
            )

        try:
            if getattr(parsed.dt, "tz", None) is None:
                parsed = parsed.dt.tz_localize(
                    timezone, ambiguous="raise", nonexistent="raise"
                )
            else:
                parsed = parsed.dt.tz_convert(timezone)
        except Exception as exc:
            report.add_error(
                f"Time parse error in file [{file_name}] signal [{signal_name}]: {exc}"
            )
            parsed = pd.Series([pd.NaT] * len(df), index=df.index)

        df["time_parsed"] = parsed
        return

    parsed = pd.to_numeric(df["time"], errors="coerce")
    bad_idx = parsed[parsed.isna()].index.tolist()
    for ridx in bad_idx:
        report.add_error(
            f"Time parse error in file [{file_name}] row [{ridx}] value [{df.at[ridx, 'time']}]: not a numeric index"
        )

    non_integer_idx = parsed[(parsed.notna()) & (parsed % 1 != 0)].index.tolist()
    for ridx in non_integer_idx:
        report.add_error(
            f"Time parse error in file [{file_name}] row [{ridx}] value [{df.at[ridx, 'time']}]: index must be an integer value"
        )

    negative_idx = parsed[(parsed.notna()) & (parsed < 0)].index.tolist()
    for ridx in negative_idx:
        report.add_error(
            f"Time parse error in file [{file_name}] row [{ridx}] value [{df.at[ridx, 'time']}]: index must be >= 0"
        )

    df["time_parsed"] = parsed


def _parse_and_validate_time_axis(
    signal_name: str,
    df: pd.DataFrame,
    time_axis_type: str,
    timezone: str | None,
    report: ValidationReport,
) -> None:
    _coerce_time_axis(signal_name, df, time_axis_type, timezone, report)


def _validate_numeric_columns(
    signal_name: str, df: pd.DataFrame, report: ValidationReport
) -> None:
    file_name = str(df.attrs.get("file_name", f"{signal_name}.csv"))

    for col in SIGNAL_CONFIG[signal_name]["numeric_columns"]:
        series = pd.to_numeric(df[col], errors="coerce")
        bad_idx = series[series.isna()].index.tolist()
        for ridx in bad_idx:
            report.add_error(
                f"Non-numeric/NaN value in file [{file_name}] signal [{signal_name}] column [{col}] row [{ridx}]"
            )

        arr = series.to_numpy(dtype=float, na_value=np.nan)
        inf_idx = series.index[np.isinf(arr)].tolist()
        for ridx in inf_idx:
            report.add_error(
                f"Infinite value in file [{file_name}] signal [{signal_name}] column [{col}] row [{ridx}]"
            )

        if signal_name in {"solar", "demand"}:
            neg_idx = series[series < 0].index.tolist()
            for ridx in neg_idx:
                report.add_error(
                    f"Negative value in file [{file_name}] signal [{signal_name}] column [{col}] row [{ridx}]"
                )

        df[col] = series


def _validate_monotonic_per_device(
    signal_name: str,
    df: pd.DataFrame,
    time_axis_type: str,
    report: ValidationReport,
) -> None:
    file_name = str(df.attrs.get("file_name", f"{signal_name}.csv"))
    zero = pd.Timedelta(0) if time_axis_type == "datetime" else 0

    if "device_id" not in df.columns:
        ts = df["time_parsed"].dropna()
        diffs = ts.diff().dropna()
        bad = diffs[diffs <= zero]
        if not bad.empty:
            bad_row = bad.index[0]
            report.add_error(
                f"Non-monotonic time in file [{file_name}] signal [{signal_name}] at row [{bad_row}]"
            )
        return

    for device_id, grp in df.groupby("device_id", sort=False):
        ts = grp["time_parsed"].dropna()
        if ts.empty:
            continue
        diffs = ts.diff().dropna()
        bad = diffs[diffs <= zero]
        if not bad.empty:
            bad_row = bad.index[0]
            report.add_error(
                f"Non-monotonic time in file [{file_name}] signal [{signal_name}] device [{device_id}] at row [{bad_row}]"
            )


def _validate_device_sets(
    signal_dfs: dict[str, pd.DataFrame],
    required_signals: list[str],
    report: ValidationReport,
) -> list[str]:
    base_signals = [sig for sig in required_signals if sig != "temperature"]
    device_sets: dict[str, set[str]] = {}
    reference_signal: str | None = None
    reference_count: int | None = None

    for sig in base_signals:
        df = signal_dfs.get(sig)
        if df is None or "device_id" not in df.columns:
            report.add_error(f"Missing device_id column for required signal [{sig}]")
            continue
        devices = set(df["device_id"].astype(str).unique().tolist())
        if not devices:
            report.add_error(f"No devices found in signal [{sig}]")
        if reference_count is None:
            reference_signal = sig
            reference_count = len(devices)
        elif len(devices) != reference_count:
            report.add_error(
                f"Device count mismatch between [{reference_signal}] and [{sig}]: expected [{reference_count}] devices but found [{len(devices)}]"
            )
        device_sets[sig] = devices

    if base_signals and all(sig in device_sets for sig in base_signals):
        ref_signal = base_signals[0]
        ref = device_sets[ref_signal]
        for sig in base_signals[1:]:
            if device_sets[sig] != ref:
                report.add_error(
                    f"Inconsistent device_id set between [{ref_signal}] and [{sig}]"
                )

    canonical_devices = (
        sorted(device_sets.get(base_signals[0], set())) if base_signals else []
    )

    temp_df = signal_dfs.get("temperature")
    if temp_df is not None and "device_id" in temp_df.columns:
        temp_devices = set(temp_df["device_id"].astype(str).unique().tolist())
        if reference_count is not None and len(temp_devices) != reference_count:
            report.add_error(
                f"Device count mismatch between [{reference_signal}] and [temperature]: expected [{reference_count}] devices but found [{len(temp_devices)}]"
            )
        if canonical_devices and temp_devices != set(canonical_devices):
            report.add_error(
                "Inconsistent device_id set between [temperature] and required signals"
            )

    return canonical_devices


def _has_n_consecutive_true(mask: Any, run_len: int) -> bool:
    arr = np.asarray(mask, dtype=np.bool_)
    if run_len <= 0:
        return True
    if arr.size < run_len:
        return False

    # Find starts/ends of True runs via transitions in a padded boolean array.
    padded = np.concatenate(([False], arr, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return bool(np.any((ends - starts) >= run_len))


def _has_contiguous_run(index: pd.Index, *, expected_delta: Any, n_points: int) -> bool:
    if n_points <= 0:
        return True
    if len(index) < n_points:
        return False
    if n_points == 1:
        return True

    diffs = index.to_series().diff().iloc[1:]
    matches = diffs == expected_delta
    return _has_n_consecutive_true(matches.to_numpy(), run_len=n_points - 1)


def _format_time_value(value: Any) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return int(value) if isinstance(value, (int, float)) else str(value)


def _validate_overlap_and_episode_coverage(
    signal_dfs: dict[str, pd.DataFrame],
    required_signals: list[str],
    devices: list[str],
    episode_length: int,  # number of time steps required for one episode
    time_axis_type: str,  # either "datetime" or "index"
    cadence: int,  # can be minutes for datetime axis or index step for index axis
    report: ValidationReport,
) -> dict[str, Any]:
    def times_for(signal: str, device: str) -> pd.Index:
        df = signal_dfs[signal]
        if "device_id" not in df.columns:
            return pd.Index(df["time_parsed"].dropna().unique()).sort_values()

        out = df[df["device_id"].astype(str) == device]["time_parsed"].dropna().unique()
        return pd.Index(out).sort_values()

    overlap_starts: list[Any] = []
    overlap_ends: list[Any] = []

    for device in devices:
        signal_indexes = [times_for(sig, device) for sig in required_signals]
        common = signal_indexes[0]
        for idx in signal_indexes[1:]:
            common = common.intersection(idx)

        if len(common) == 0:
            report.add_error(
                f"No overlapping time keys across signals for device [{device}]"
            )
            continue

        overlap_starts.append(common.min())
        overlap_ends.append(common.max())

        if time_axis_type == "datetime":
            common_dt = pd.DatetimeIndex(common).sort_values()
            ok = _has_contiguous_run(
                common_dt,
                expected_delta=pd.Timedelta(minutes=cadence),
                n_points=episode_length,
            )
            cadence_text = f"{cadence} minute resolution"
        else:
            common_idx = pd.Index(common).astype(int).sort_values()
            ok = _has_contiguous_run(
                common_idx, expected_delta=cadence, n_points=episode_length
            )
            cadence_text = f"index step={cadence}"

        if not ok:
            report.add_error(
                f"Insufficient contiguous overlap for device [{device}] to form one full episode of length [{episode_length}] at [{cadence_text}]"
            )

    return {
        "overlap_start": _format_time_value(
            min(overlap_starts) if overlap_starts else None
        ),
        "overlap_end": _format_time_value(max(overlap_ends) if overlap_ends else None),
    }


def load_dataset_manifest(
    dataset_dir: Path,
    report: ValidationReport,
) -> dict[str, Any] | None:
    manifest_path = dataset_dir / "manifest.json"
    default_manifest_path = Path(__file__).resolve().parent / DEFAULT_MANIFEST_FILE
    if not manifest_path.exists():
        if not default_manifest_path.exists():
            report.add_error("Missing required file [manifest.json]")
            return None
        manifest_path = default_manifest_path
        report.warnings.append(
            f"manifest.json not found in dataset; using fallback [{default_manifest_path}]."
        )

    try:
        manifest = _load_json(manifest_path)
    except Exception as exc:
        report.add_error(f"Could not parse manifest.json: {exc}")
        return None

    validate_manifest_schema(manifest, report)
    if report.errors:
        return None

    schema_version = str(manifest.get("schema_version", "")).strip()
    if not is_supported_schema_version(schema_version):
        supported = ", ".join(SUPPORTED_SCHEMA_VERSIONS)
        report.add_error(
            f"Unsupported schema_version [{schema_version}]. Supported versions: {supported}"
        )
        return None

    return manifest


def _resolve_time_axis_settings(
    manifest: dict[str, Any],
) -> tuple[str, str | None, int]:
    time_axis = manifest["time_axis"]
    time_axis_type = str(time_axis["type"])
    timezone: str | None = (
        str(manifest.get("timezone")) if "timezone" in manifest else None
    )
    cadence = (
        int(time_axis["frequency_minutes"])
        if time_axis_type == "datetime"
        else int(time_axis["step"])
    )
    return time_axis_type, timezone, cadence


def _resolve_required_signals_from_agents(
    manifest: dict[str, Any],
    *,
    agent_configs: list[dict[str, Any]],
    contract_variant: str | None = None,
    block_contract_variants: dict[str, str] | None = None,
    report: ValidationReport,
) -> tuple[list[str], list[str]]:
    manifest_variant_raw = manifest.get("block_contract_variant")
    resolved_contract_variant = (
        str(contract_variant).strip()
        if contract_variant is not None
        else str(manifest_variant_raw).strip()
    )
    if not resolved_contract_variant:
        report.add_error("Resolved block contract variant must be non-empty.")
        return [], []

    try:
        requirements = resolve_block_signal_requirements(
            agent_configs,
            contract_variant=resolved_contract_variant,
            block_contract_variants=block_contract_variants,
        )
    except Exception as exc:
        report.add_error(f"Could not resolve block signal requirements: {exc}")
        return [], []

    required_signal_names = sorted(
        signal
        for signal, device_ids in requirements.required_devices_by_signal.items()
        if len(device_ids) > 0
    )
    required_block_types_by_signal: dict[str, list[str]] = {}
    for signal in required_signal_names:
        device_ids = requirements.required_devices_by_signal[signal]
        required_block_types_by_signal[signal] = sorted(
            {requirements.devices[idx].block_type for idx in device_ids}
        )
    required_dataset_signals = sorted(
        {SIGNAL_TO_DATASET_SIGNAL[signal] for signal in required_signal_names}
    )
    for signal in required_signal_names:
        dataset_signal = SIGNAL_TO_DATASET_SIGNAL[signal]
        block_types = required_block_types_by_signal[signal]
        if dataset_signal not in manifest.get("files", {}):
            report.add_error(
                f"Manifest missing dataset signal [{dataset_signal}] for required signal [{signal}] "
                f"needed by block types {block_types}."
            )
        if dataset_signal not in manifest.get("signal_mappings", {}):
            report.add_error(
                f"Manifest missing signal_mappings entry [{dataset_signal}] for required signal [{signal}] "
                f"needed by block types {block_types}."
            )

    return required_signal_names, required_dataset_signals


def _resolve_required_dataset_signals_from_manifest(
    manifest: dict[str, Any],
) -> list[str]:
    return sorted(signal for signal in manifest.get("files", {}) if signal in SIGNAL_CONFIG)


def _load_and_preprocess_signals(
    dataset_dir: Path,
    manifest: dict[str, Any],
    required_dataset_signals: list[str],
    report: ValidationReport,
) -> dict[str, pd.DataFrame]:
    raw_signal_dfs: dict[str, pd.DataFrame] = {}
    for signal in required_dataset_signals:
        df = _canonicalize_signal_df(dataset_dir, signal, manifest, report)
        if df is None:
            continue
        raw_signal_dfs[signal] = df

    time_axis_type, _, _ = _resolve_time_axis_settings(manifest)
    return apply_preprocessing_pipeline(
        raw_signal_dfs,
        manifest,
        time_axis_type=time_axis_type,
        signal_config=SIGNAL_CONFIG,
        report=report,
    )


def _prepare_validation_inputs(
    dataset_dir: Path,
    *,
    agent_configs: list[dict[str, Any]] | None = None,
    contract_variant: str | None = None,
    block_contract_variants: dict[str, str] | None = None,
) -> tuple[
    dict[str, Any] | None,
    dict[str, pd.DataFrame],
    ValidationReport,
    list[str],
]:
    report = ValidationReport()
    manifest = load_dataset_manifest(dataset_dir, report)
    if manifest is None:
        return None, {}, report, []

    if agent_configs is None:
        required_dataset_signals = _resolve_required_dataset_signals_from_manifest(
            manifest
        )
    else:
        if not isinstance(agent_configs, list) or len(agent_configs) == 0:
            report.add_error(
                "Loading/preprocessing with agent_configs requires a non-empty list."
            )
            return manifest, {}, report, []
        _, required_dataset_signals = _resolve_required_signals_from_agents(
            manifest,
            agent_configs=agent_configs,
            contract_variant=contract_variant,
            block_contract_variants=block_contract_variants,
            report=report,
        )
        if report.errors:
            return manifest, {}, report, []

    signal_dfs = _load_and_preprocess_signals(
        dataset_dir,
        manifest,
        required_dataset_signals,
        report,
    )
    return manifest, signal_dfs, report, required_dataset_signals


def load_and_preprocess_dataset(
    dataset_dir: Path,
    *,
    agent_configs: list[dict[str, Any]] | None = None,
    contract_variant: str | None = None,
    block_contract_variants: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, pd.DataFrame], ValidationReport]:
    manifest, signal_dfs, report, _ = _prepare_validation_inputs(
        dataset_dir,
        agent_configs=agent_configs,
        contract_variant=contract_variant,
        block_contract_variants=block_contract_variants,
    )
    return manifest, signal_dfs, report


def validate_dataset(
    dataset_dir: Path,
    *,
    agent_configs: list[dict[str, Any]],
    contract_variant: str | None = None,
    block_contract_variants: dict[str, str] | None = None,
    full_validate: bool = False,
) -> ValidationReport:
    report = ValidationReport()

    if not isinstance(agent_configs, list) or len(agent_configs) == 0:
        report.add_error(
            "Validation requires non-empty external agent_configs (e.g. from a conf file)."
        )
        return report

    manifest, signal_dfs, preproc_report, required_dataset_signals = _prepare_validation_inputs(
        dataset_dir,
        agent_configs=agent_configs,
        contract_variant=contract_variant,
        block_contract_variants=block_contract_variants,
    )
    report.errors.extend(preproc_report.errors)
    report.warnings.extend(preproc_report.warnings)
    if manifest is None:
        return report
    report.manifest = manifest
    if report.errors:
        return report

    time_axis_type, timezone, cadence = _resolve_time_axis_settings(manifest)
    episode_length = int(manifest["episode_length"])

    for signal, df in signal_dfs.items():
        print(f"    Validating signal [{signal}] with {len(df)} rows...")
        if full_validate:
            _validate_rows_against_schema(signal, df, report)
        _validate_numeric_columns(signal, df, report)
        _parse_and_validate_time_axis(signal, df, time_axis_type, timezone, report)
        _validate_monotonic_per_device(signal, df, time_axis_type, report)

    required = set(required_dataset_signals)
    if not required.issubset(set(signal_dfs.keys())):
        missing = sorted(required.difference(set(signal_dfs.keys())))
        report.add_error(
            f"Validation aborted: missing validated dataframes for signals {missing}"
        )
        return report

    devices = _validate_device_sets(
        signal_dfs,
        required_dataset_signals,
        report,
    )
    if not devices:
        report.add_error(
            "No valid canonical device_id set derived from required signals"
        )

    overlap_summary = _validate_overlap_and_episode_coverage(
        signal_dfs,
        required_dataset_signals,
        devices,
        episode_length=episode_length,
        time_axis_type=time_axis_type,
        cadence=cadence,
        report=report,
    )

    all_times: list[Any] = []
    for df in signal_dfs.values():
        all_times.extend(df["time_parsed"].dropna().tolist())

    report.summary = {
        "dataset_id": manifest.get("dataset_id"),
        "time_axis_type": time_axis_type,
        "timezone": timezone,
        "cadence": cadence,
        "episode_length": episode_length,
        "signals_checked": sorted(signal_dfs.keys()),
        "total_devices": len(devices),
        "devices": devices,
        "time_range_start": _format_time_value(min(all_times) if all_times else None),
        "time_range_end": _format_time_value(max(all_times) if all_times else None),
        "overlap_start": overlap_summary["overlap_start"],
        "overlap_end": overlap_summary["overlap_end"],
    }

    return report


def _print_report(report: ValidationReport) -> None:
    if report.ok:
        print("Validation Successful")
        if report.warnings:
            print("Warnings:")
            for w in report.warnings:
                print(f"  - {w}")
        print("Summary:")
        for k, v in report.summary.items():
            print(f"  - {k}: {v}")
        return

    print("Validation Failed")
    print("Errors:")
    for err in report.errors:
        print(f"  - {err}")
    if report.summary:
        print("Partial Summary:")
        for k, v in report.summary.items():
            print(f"  - {k}: {v}")
    if report.warnings:
        print("Warnings:")
        for w in report.warnings:
            print(f"  - {w}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a SAGEflex multi-file dataset folder with manifest + CSV signals. "
            "Basic validation is the default; full validation adds row-by-row schema checks."
        )
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Path to folder containing manifest.json and CSV signal files",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to Python config file containing config['agent_configs']",
    )
    parser.add_argument(
        "--contract-variant",
        type=str,
        default=None,
        help="Optional override for default block contract variant (defaults to manifest value).",
    )
    parser.add_argument(
        "--basic-validate",
        action="store_true",
        default=False,
        help=(
            "Run fast validation: manifest schema, required files, mappings, device counts, "
            "and vectorized numeric/time checks. This is the default when no validation flag is supplied."
        ),
    )
    parser.add_argument(
        "--full-validate",
        action="store_true",
        default=False,
        help=(
            "Run the slow row-by-row schema validator in addition to the basic checks."
        ),
    )
    args = parser.parse_args()

    validation_flag_count = sum(
        1 for flag in (args.basic_validate, args.full_validate) if flag
    )
    if validation_flag_count > 1:
        parser.error("Choose at most one of --basic-validate or --full-validate.")

    dataset_dir = args.dataset_dir.resolve()
    config = _load_python_config_dict(args.config.resolve())
    agent_configs = config.get("agent_configs")
    config_contract_variant = config.get("block_contract_variant")
    config_block_contract_variants = config.get("block_contract_variants")
    if not isinstance(agent_configs, list):
        print(
            f"Validation Failed\nErrors:\n  - Config [{args.config}] missing list field config['agent_configs']"
        )
        return 1

    report = validate_dataset(
        dataset_dir,
        agent_configs=agent_configs,
        contract_variant=(
            args.contract_variant
            if args.contract_variant is not None
            else (
                str(config_contract_variant).strip()
                if config_contract_variant is not None
                else None
            )
        ),
        block_contract_variants=(
            config_block_contract_variants
            if isinstance(config_block_contract_variants, dict)
            else None
        ),
        full_validate=args.full_validate,
    )
    _print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
