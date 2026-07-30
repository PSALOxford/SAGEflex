"""
Pre-validation Data Preprocessing

Optional manifest-defined pipeline of transformations on the raw
signal data frames loaded from CSVs. Implemented routines are available in
the `StepRegistry`. They inlcude:
- `resample_to_episode_length`: resamples all signals to a common episode-aligned cadence.
- `synthesize_demand_from_price_solar`: creates synthetic demand signal based on price and solar with optional randomization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias

import numpy as np
import pandas as pd


class ReportLike(Protocol):
    def add_error(self, message: str) -> None: ...


SignalDataFrames = dict[str, pd.DataFrame]
SignalConfig = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class PreprocessContext:
    manifest: dict[str, Any]
    time_axis_type: str
    signal_config: SignalConfig


class PreprocessStep(Protocol):
    def __call__(
        self,
        signal_dfs: SignalDataFrames,
        *,
        step_config: dict[str, Any],
        ctx: PreprocessContext,
        report: ReportLike,
    ) -> SignalDataFrames: ...


#: A registry mapping valid preprocessing step names to their functions.
StepRegistry: TypeAlias = dict[str, PreprocessStep]


def _resample_index_signal_df(
    signal_name: str,
    df: pd.DataFrame,
    *,
    source_steps_per_day: int,
    target_steps_per_day: int,
    value_cols: list[str],
    report: ReportLike,
) -> pd.DataFrame:
    if source_steps_per_day <= 0 or target_steps_per_day <= 0:
        report.add_error(
            f"Preprocessing config for signal [{signal_name}] must use positive source/target steps."
        )
        return df

    file_name = str(df.attrs.get("file_name", f"{signal_name}.csv"))

    if "device_id" in df.columns:
        grouped = [
            (str(device_id), grp.copy())
            for device_id, grp in df.groupby("device_id", sort=False)
        ]
    else:
        grouped = [("__site__", df.copy())]

    out_frames: list[pd.DataFrame] = []
    x_orig = np.linspace(0.0, source_steps_per_day - 1, num=source_steps_per_day)
    x_target = np.linspace(0.0, source_steps_per_day - 1, num=target_steps_per_day)

    for device_id, grp in grouped:
        time_numeric = pd.to_numeric(grp["time"], errors="coerce")
        if time_numeric.isna().any():
            report.add_error(
                f"Preprocessing error in file [{file_name}] signal [{signal_name}] device [{device_id}]: non-numeric time values for index resampling."
            )
            return df
        grp = grp.assign(time=time_numeric.astype(int)).sort_values("time")
        n_rows = len(grp)
        if n_rows % source_steps_per_day != 0:
            report.add_error(
                f"Preprocessing error in file [{file_name}] signal [{signal_name}] device [{device_id}]: "
                f"row count [{n_rows}] is not divisible by source_steps_per_day [{source_steps_per_day}]."
            )
            return df

        n_days = n_rows // source_steps_per_day
        out_data: dict[str, Any] = {
            "time": np.arange(n_days * target_steps_per_day, dtype=int),
        }
        if device_id != "__site__":
            out_data["device_id"] = np.array(
                [device_id] * (n_days * target_steps_per_day)
            )

        for value_col in value_cols:
            values = pd.to_numeric(grp[value_col], errors="coerce").to_numpy(
                dtype=float
            )
            if np.isnan(values).any():
                report.add_error(
                    f"Preprocessing error in file [{file_name}] signal [{signal_name}] device [{device_id}]: "
                    f"non-numeric values in column [{value_col}] before interpolation."
                )
                return df
            day_blocks = values.reshape(n_days, source_steps_per_day)
            interp_blocks = np.stack(
                [np.interp(x_target, x_orig, day_block) for day_block in day_blocks],
                axis=0,
            )
            out_data[value_col] = interp_blocks.reshape(-1)

        out_frames.append(pd.DataFrame(out_data))

    out_df = pd.concat(out_frames, ignore_index=True)
    out_df.attrs["file_name"] = file_name
    return out_df


def _step_resample_to_episode_length(
    signal_dfs: SignalDataFrames,
    *,
    step_config: dict[str, Any],
    ctx: PreprocessContext,
    report: ReportLike,
) -> SignalDataFrames:
    if ctx.time_axis_type != "index":
        report.add_error(
            "Preprocessing resample_to_episode_length currently supports only index time axis."
        )
        return signal_dfs

    target_steps = int(
        step_config.get("target_steps_per_day", ctx.manifest.get("episode_length", 0))
    )
    source_map = step_config.get("source_steps_per_day", {})
    if not isinstance(source_map, dict):
        report.add_error(
            "manifest preprocessing step [resample_to_episode_length] requires source_steps_per_day object."
        )
        return signal_dfs

    out = dict(signal_dfs)
    for signal_name, df in list(out.items()):
        source_steps_raw = source_map.get(signal_name)
        if source_steps_raw is None:
            continue
        source_steps = int(source_steps_raw)
        value_cols = list(ctx.signal_config[signal_name]["numeric_columns"])
        out[signal_name] = _resample_index_signal_df(
            signal_name,
            df,
            source_steps_per_day=source_steps,
            target_steps_per_day=target_steps,
            value_cols=value_cols,
            report=report,
        )
    return out


def _step_synthesize_demand_from_price_solar(
    signal_dfs: SignalDataFrames,
    *,
    step_config: dict[str, Any],
    ctx: PreprocessContext,
    report: ReportLike,
) -> SignalDataFrames:
    del ctx
    price_df = signal_dfs.get("import_price")
    solar_df = signal_dfs.get("solar")
    if price_df is None or solar_df is None:
        report.add_error(
            "Preprocessing synthesize_demand_from_price_solar requires both [import_price] and [solar] signals."
        )
        return signal_dfs

    if "device_id" not in price_df.columns or "device_id" not in solar_df.columns:
        report.add_error(
            "Preprocessing synthesize_demand_from_price_solar requires device_id columns in import_price and solar."
        )
        return signal_dfs

    merged = price_df[["time", "device_id", "import_price"]].merge(
        solar_df[["time", "device_id", "solar"]],
        on=["time", "device_id"],
        how="inner",
    )
    if merged.empty:
        report.add_error(
            "Preprocessing synthesize_demand_from_price_solar found no overlapping [time, device_id] rows between price and solar."
        )
        return signal_dfs

    max_import = float(merged["import_price"].max())
    if max_import <= 0:
        report.add_error(
            "Preprocessing synthesize_demand_from_price_solar requires positive max import_price."
        )
        return signal_dfs

    base_shape = merged["import_price"].to_numpy(dtype=float) / max_import
    solar_max_by_device = merged.groupby("device_id", sort=False)["solar"].transform(
        "max"
    )
    demand_scaler = solar_max_by_device.to_numpy(dtype=float) * 0.3
    demand = base_shape * demand_scaler

    randomize = bool(step_config.get("randomize", True))
    if randomize:
        seed = int(step_config.get("seed", 42)) + 202
        min_factor = float(step_config.get("min_factor", 0.7))
        max_factor = float(step_config.get("max_factor", 1.3))
        if min_factor > max_factor:
            report.add_error(
                "Preprocessing synthesize_demand_from_price_solar requires min_factor <= max_factor."
            )
            return signal_dfs
        rng = np.random.default_rng(seed)
        demand = demand * rng.uniform(min_factor, max_factor, size=demand.shape[0])

    if bool(step_config.get("clip_nonnegative", False)):
        demand = np.maximum(demand, 0.0)

    demand_df = merged[["time", "device_id"]].copy()
    demand_df["demand"] = demand
    if "demand" in signal_dfs:
        demand_df.attrs["file_name"] = str(
            signal_dfs["demand"].attrs.get("file_name", "demand.csv")
        )
    else:
        demand_df.attrs["file_name"] = "demand.csv"

    out = dict(signal_dfs)
    out["demand"] = demand_df
    return out


_STEP_REGISTRY: StepRegistry = {
    "resample_to_episode_length": _step_resample_to_episode_length,
    "synthesize_demand_from_price_solar": _step_synthesize_demand_from_price_solar,
}


def register_preprocess_step(name: str, step: PreprocessStep) -> None:
    key = str(name).strip()
    if not key:
        raise ValueError("Preprocess step name must be non-empty.")
    _STEP_REGISTRY[key] = step


def list_preprocess_steps() -> tuple[str, ...]:
    return tuple(sorted(_STEP_REGISTRY))


def _normalize_pipeline(
    preprocessing: dict[str, Any],
    *,
    report: ReportLike,
) -> list[dict[str, Any]]:
    pipeline = preprocessing.get("pipeline")
    normalized: list[dict[str, Any]] = []

    if pipeline is None:
        report.add_error(
            "manifest.preprocessing.pipeline is required when manifest.preprocessing is provided."
        )
        return []

    if pipeline is not None:
        if not isinstance(pipeline, list):
            report.add_error("manifest.preprocessing.pipeline must be a list.")
            return []

        for idx, raw_step in enumerate(pipeline):
            if not isinstance(raw_step, dict):
                report.add_error(
                    f"manifest.preprocessing.pipeline[{idx}] must be a dictionary."
                )
                continue
            step_name = str(raw_step.get("name", "")).strip()
            if not step_name:
                report.add_error(
                    f"manifest.preprocessing.pipeline[{idx}] is missing non-empty field [name]."
                )
                continue
            step_cfg = {k: v for k, v in raw_step.items() if k != "name"}
            normalized.append({"name": step_name, "config": step_cfg})
    return normalized


def apply_preprocessing_pipeline(
    signal_dfs: SignalDataFrames,
    manifest: dict[str, Any],
    *,
    time_axis_type: str,
    signal_config: SignalConfig,
    report: ReportLike,
) -> SignalDataFrames:
    preprocessing = manifest.get("preprocessing")
    if preprocessing is None:
        return signal_dfs
    if not isinstance(preprocessing, dict):
        report.add_error("manifest.preprocessing must be an object when provided.")
        return signal_dfs

    pipeline = _normalize_pipeline(preprocessing, report=report)
    if not pipeline:
        return signal_dfs

    ctx = PreprocessContext(
        manifest=manifest,
        time_axis_type=time_axis_type,
        signal_config=signal_config,
    )

    out = dict(signal_dfs)
    for step in pipeline:
        step_name = step["name"]
        step_cfg = step["config"]
        step_impl = _STEP_REGISTRY.get(step_name)
        if step_impl is None:
            report.add_error(
                f"Unsupported preprocessing step [{step_name}]. Supported steps: {list_preprocess_steps()}"
            )
            continue
        out = step_impl(
            out,
            step_config=step_cfg,
            ctx=ctx,
            report=report,
        )
    return out
