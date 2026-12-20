#!/usr/bin/env python3
"""Rebuild the realistic bundled profile library from the GradMA source files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = (
    REPOSITORY_ROOT
    / "src"
    / "sageflex"
    / "examples"
    / "datasets"
    / "realistic_default"
)
TARGET_INTERVAL_SECONDS = 15 * 60
SOURCE_DAYS = 365
TARGET_STEPS = SOURCE_DAYS * 24 * 60 * 60 // TARGET_INTERVAL_SECONDS
RESIDENTIAL_PROFILE_COUNT = 20
RESIDENTIAL_OUTPUT_IDS = tuple(
    f"clnr_home_{profile_index:02d}"
    for profile_index in range(RESIDENTIAL_PROFILE_COUNT)
)

SOURCE_FILES = {
    "residential_load": (
        Path("res_load_data/processed_res_load_data.csv"),
        "a9bc27c5130b5d4e6cf9867dcb7002f664e7fea5b46ac2a158aa43844093f38c",
    ),
    "tariff": (
        Path("agile-half-hour-actual-rates-2025.csv"),
        "3fea9630125b8b428234a5b55f17eb9b02cf4f2ebc5870aaf2348e76ae72dab9",
    ),
    "solar": (
        Path("ninja_pv_oxford_2023_raw.csv"),
        "8557f508faa16417f98e00c216c153403cc64d956481ad9fa8022396e39c899f",
    ),
    "weather": (
        Path("ninja_temp_oxford_2023_raw.csv"),
        "6bd3fe3a2716b92ad6aca425ffc169ccc6ec4348f23cf95212e4b012a85e2f3d",
    ),
}
GENERATED_FILENAMES = (
    "agent.csv",
    "demand.csv",
    "heat_pump.csv",
    "manifest.json",
    "provenance.json",
    "solar.csv",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="GradMA sageflex_environments/data directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Bundled source directory to create or check.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild in a temporary directory and compare with tracked bytes.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_paths(source_root: Path) -> dict[str, Path]:
    source_paths: dict[str, Path] = {}
    for source_name, (relative_path, expected_sha256) in SOURCE_FILES.items():
        source_path = source_root / relative_path
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing {source_name} source: {source_path}")
        observed_sha256 = _sha256(source_path)
        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"Unexpected bytes for {source_name}: {source_path}. "
                f"Expected SHA-256 {expected_sha256}, observed {observed_sha256}."
            )
        source_paths[source_name] = source_path
    return source_paths


def _linear_resample(
    source_values: np.ndarray,
    *,
    source_interval_seconds: int,
) -> np.ndarray:
    """Interpolate one or more regular source rows onto the 15-minute grid."""
    rows = np.asarray(source_values, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None, :]
    source_duration_seconds = rows.shape[1] * source_interval_seconds
    if source_duration_seconds != SOURCE_DAYS * 24 * 60 * 60:
        raise ValueError(
            "Every source row must contain exactly 365 complete days before "
            "resampling."
        )
    source_times = (
        np.arange(rows.shape[1], dtype=np.float64) * source_interval_seconds
    )
    target_times = (
        np.arange(TARGET_STEPS, dtype=np.float64) * TARGET_INTERVAL_SECONDS
    )
    interpolated_rows = [
        np.interp(
            target_times,
            np.append(source_times, source_duration_seconds),
            np.append(row, row[-1]),
        )
        for row in rows
    ]
    return np.asarray(interpolated_rows, dtype=np.float32)


def _profile_frame(
    profile_rows: np.ndarray,
    *,
    source_ids: tuple[str, ...],
    id_column: str,
    signal_column: str,
) -> pd.DataFrame:
    if profile_rows.shape != (len(source_ids), TARGET_STEPS):
        raise ValueError(
            f"Expected {(len(source_ids), TARGET_STEPS)} profile values, "
            f"received {profile_rows.shape}."
        )
    return pd.DataFrame(
        {
            "time_idx": np.tile(np.arange(TARGET_STEPS), len(source_ids)),
            id_column: np.repeat(source_ids, TARGET_STEPS),
            signal_column: profile_rows.reshape(-1),
        }
    )


def _write_csv(profile_frame: pd.DataFrame, output_path: Path) -> None:
    profile_frame.to_csv(
        output_path,
        index=False,
        float_format="%.8g",
        lineterminator="\n",
    )


def _residential_profiles(
    source_path: Path,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...], tuple[str, ...], np.ndarray]:
    source_columns = pd.read_csv(source_path, nrows=0).columns.tolist()
    if not source_columns or source_columns[0] != "DateTime":
        raise ValueError("Residential source must begin with a DateTime column.")
    household_ids = tuple(source_columns[1 : RESIDENTIAL_PROFILE_COUNT + 1])
    if len(household_ids) != RESIDENTIAL_PROFILE_COUNT:
        raise ValueError(
            f"Residential source must contain at least {RESIDENTIAL_PROFILE_COUNT} "
            "household columns."
        )

    source_frame = pd.read_csv(
        source_path,
        usecols=["DateTime", *household_ids],
        parse_dates=["DateTime"],
    )
    if (
        source_frame["DateTime"].duplicated().any()
        or not source_frame["DateTime"].is_monotonic_increasing
    ):
        raise ValueError("Residential timestamps must be unique and increasing.")

    # GradMA's published processed array starts at 2012-01-01 after discarding
    # an incomplete prefix. Reconstruct that mapping from the audited timestamped
    # table, retaining only days with all 48 half-hour intervals.
    source_frame = source_frame[
        source_frame["DateTime"] >= pd.Timestamp("2012-01-01")
    ]
    complete_day_values: list[np.ndarray] = []
    selected_dates: list[str] = []
    for source_day, day_frame in source_frame.groupby(
        source_frame["DateTime"].dt.normalize(), sort=True
    ):
        expected_times = pd.date_range(source_day, periods=48, freq="30min")
        if not np.array_equal(
            day_frame["DateTime"].to_numpy(), expected_times.to_numpy()
        ):
            continue
        complete_day_values.append(
            day_frame.loc[:, household_ids].to_numpy(dtype=np.float64).T
        )
        selected_dates.append(source_day.date().isoformat())
        if len(complete_day_values) == SOURCE_DAYS:
            break
    if len(complete_day_values) != SOURCE_DAYS:
        raise ValueError(
            f"Residential source contains only {len(complete_day_values)} complete "
            f"days from 2012-01-01; {SOURCE_DAYS} are required."
        )

    first_day = pd.Timestamp(selected_dates[0])
    last_day = pd.Timestamp(selected_dates[-1])
    selected_date_set = set(selected_dates)
    omitted_dates = tuple(
        source_day.date().isoformat()
        for source_day in pd.date_range(first_day, last_day, freq="1D")
        if source_day.date().isoformat() not in selected_date_set
    )
    half_hour_rows = np.stack(complete_day_values, axis=1).reshape(
        RESIDENTIAL_PROFILE_COUNT, -1
    )
    annual_maxima = half_hour_rows.max(axis=1, keepdims=True)
    if (
        not np.isfinite(half_hour_rows).all()
        or np.any(half_hour_rows < 0.0)
        or np.any(annual_maxima <= 0.0)
    ):
        raise ValueError(
            "Residential source contains invalid, negative, or zero profiles."
        )
    normalized_rows = half_hour_rows / annual_maxima
    return (
        _linear_resample(
            normalized_rows,
            source_interval_seconds=30 * 60,
        ),
        household_ids,
        tuple(selected_dates),
        omitted_dates,
        annual_maxima[:, 0],
    )


def _tariff_profiles(source_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    tariff_frame = pd.read_csv(source_path)
    required_columns = (
        "Period from",
        "Agile Import price (p/kWh)",
        "Agile Export price (p/kWh)",
    )
    if any(column not in tariff_frame for column in required_columns):
        raise ValueError(f"Tariff source is missing columns: {required_columns}")
    period_start = pd.to_datetime(
        tariff_frame["Period from"], dayfirst=True, errors="raise"
    )
    if period_start.duplicated().any():
        raise ValueError("Tariff source contains duplicate period starts.")
    tariff_frame = tariff_frame.set_index(period_start)
    regular_half_hours = pd.date_range(
        "2025-01-01",
        periods=SOURCE_DAYS * 48,
        freq="30min",
    )
    price_columns = list(required_columns[1:])
    regular_prices = tariff_frame.reindex(regular_half_hours)[price_columns]
    missing_interval_count = int(regular_prices.isna().any(axis=1).sum())
    regular_prices = regular_prices.interpolate(
        method="linear", limit_direction="both"
    )
    if regular_prices.isna().any().any():
        raise ValueError("Tariff regularisation left missing values.")
    prices_gbp_per_kwh = regular_prices.to_numpy(dtype=np.float64).T / 100.0
    resampled_prices = _linear_resample(
        prices_gbp_per_kwh,
        source_interval_seconds=30 * 60,
    )
    return resampled_prices[0], resampled_prices[1], missing_interval_count


def _ninja_profile(source_path: Path, signal: str) -> np.ndarray:
    source_frame = pd.read_csv(source_path, comment="#")
    if len(source_frame) != SOURCE_DAYS * 24 or signal not in source_frame:
        raise ValueError(
            f"Expected 365 hourly {signal} values in {source_path}; "
            f"received {len(source_frame)} rows."
        )
    utc_time = pd.to_datetime(source_frame["time"], errors="raise")
    expected_time = pd.date_range("2023-01-01", periods=SOURCE_DAYS * 24, freq="1h")
    if not np.array_equal(utc_time.to_numpy(), expected_time.to_numpy()):
        raise ValueError(f"{source_path} is not the expected regular UTC year.")
    return _linear_resample(
        source_frame[signal].to_numpy(dtype=np.float64),
        source_interval_seconds=60 * 60,
    )[0]


def _manifest_document() -> dict[str, object]:
    return {
        "schema_version": "0.3.0",
        "dataset_id": "sageflex-realistic-default-v1",
        "time_axis": {
            "column": "time_idx",
            "step": 1,
            "interval_seconds": TARGET_INTERVAL_SECONDS,
            "independent_segment_seconds": 24 * 60 * 60,
        },
        "groups": {
            "agent": {
                "file": "agent.csv",
                "id_column": "agent_id",
                "signals": {
                    "import_price": "import_price__GBP_per_kWh",
                    "export_price": "export_price__GBP_per_kWh",
                },
            },
            "demand": {
                "file": "demand.csv",
                "id_column": "device_id",
                "signals": {"demand": "demand__unitless"},
            },
            "solar": {
                "file": "solar.csv",
                "id_column": "device_id",
                "signals": {"solar": "solar__unitless"},
            },
            "heat_pump": {
                "file": "heat_pump.csv",
                "id_column": "device_id",
                "signals": {"outdoor_temp": "outdoor_temp__degC"},
            },
            "distribution_demand": {
                "file": "demand.csv",
                "id_column": "device_id",
                "signals": {"demand": "demand__unitless"},
            },
            "transmission_demand": {
                "file": "demand.csv",
                "id_column": "device_id",
                "signals": {"demand": "demand__unitless"},
            },
        },
    }


def _provenance_document(
    missing_tariff_intervals: int,
    *,
    residential_household_ids: tuple[str, ...],
    residential_source_dates: tuple[str, ...],
    residential_omitted_dates: tuple[str, ...],
    residential_source_maxima: np.ndarray,
    solar_source_maximum: float,
) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "dataset_id": "sageflex-realistic-default-v1",
        "generator": "tools/build_realistic_default_data.py",
        "composite_profile_library": True,
        "calendar_alignment": (
            "Signals retain their own chronological order but come from different "
            "calendar years; equal time_idx values are not contemporaneous observations."
        ),
        "output": {
            "days": SOURCE_DAYS,
            "steps": TARGET_STEPS,
            "interval_seconds": TARGET_INTERVAL_SECONDS,
        },
        "groups": {
            "demand": {
                "source": str(SOURCE_FILES["residential_load"][0]),
                "source_sha256": SOURCE_FILES["residential_load"][1],
                "source_observation_span": (
                    f"{residential_source_dates[0]} through "
                    f"{residential_source_dates[-1]}"
                ),
                "selected_complete_day_count": len(residential_source_dates),
                "omitted_dates_within_observation_span": list(
                    residential_omitted_dates
                ),
                "source_household_id_by_output_id": dict(
                    zip(
                        RESIDENTIAL_OUTPUT_IDS,
                        residential_household_ids,
                        strict=True,
                    )
                ),
                "processed_source_maximum_by_output_id": dict(
                    zip(
                        RESIDENTIAL_OUTPUT_IDS,
                        residential_source_maxima.tolist(),
                        strict=True,
                    )
                ),
                "raw_source_documented_unit": "kWh per 30-minute interval",
                "processed_source_value_unit_status": (
                    "unresolved: GradMA renamed the raw field to kW and divided "
                    "it by two, which is not a dimensionally valid conversion "
                    "from kWh per 30-minute interval to kW"
                ),
                "transformations": [
                    "consume GradMA's timestamped processed table; its upstream "
                    "preparation renamed the raw kWh-per-period field to kW and "
                    "divided it by two, removed households with at least 1% "
                    "missing data, and linearly interpolated remaining household "
                    "gaps",
                    "select the first 20 household columns and first 365 complete "
                    "days on or after 2012-01-01",
                    "retain chronological day order while omitting incomplete source dates",
                    "normalize each selected 365-day profile by its recorded source maximum",
                    "linearly interpolate 30-minute values to 15-minute values",
                ],
            },
            "agent": {
                "source": str(SOURCE_FILES["tariff"][0]),
                "source_sha256": SOURCE_FILES["tariff"][1],
                "source_period": "2025-01-01 through 2025-12-31",
                "missing_local_intervals_filled": missing_tariff_intervals,
                "transformations": [
                    "regularize local wall-clock half hours by linear interpolation",
                    "convert pence/kWh to GBP/kWh",
                    "linearly interpolate 30-minute values to 15-minute values",
                ],
            },
            "solar": {
                "source": str(SOURCE_FILES["solar"][0]),
                "source_sha256": SOURCE_FILES["solar"][1],
                "source_period": "2023-01-01 through 2023-12-31 UTC",
                "source_profile_maximum": solar_source_maximum,
                "source_profile_maximum_unit": (
                    "kW for the source's nominal 1 kW PV system"
                ),
                "transformations": [
                    "normalize Oxford 1 kW PV output by its annual maximum",
                    "linearly interpolate hourly values to 15-minute values",
                ],
            },
            "heat_pump": {
                "source": str(SOURCE_FILES["weather"][0]),
                "source_sha256": SOURCE_FILES["weather"][1],
                "source_period": "2023-01-01 through 2023-12-31 UTC",
                "transformations": [
                    "retain outdoor temperature in degrees Celsius",
                    "linearly interpolate hourly values to 15-minute values",
                ],
            },
        },
    }


def build_profile_library(source_root: Path, output_root: Path) -> None:
    source_paths = _source_paths(source_root.resolve())
    output_root.mkdir(parents=True, exist_ok=True)

    (
        demand_rows,
        residential_household_ids,
        residential_source_dates,
        residential_omitted_dates,
        residential_source_maxima,
    ) = _residential_profiles(source_paths["residential_load"])
    _write_csv(
        _profile_frame(
            demand_rows,
            source_ids=RESIDENTIAL_OUTPUT_IDS,
            id_column="device_id",
            signal_column="demand__unitless",
        ),
        output_root / "demand.csv",
    )

    import_price, export_price, missing_tariff_intervals = _tariff_profiles(
        source_paths["tariff"]
    )
    tariff_frame = pd.DataFrame(
        {
            "time_idx": np.arange(TARGET_STEPS),
            "agent_id": "octopus_agile_2025",
            "import_price__GBP_per_kWh": import_price,
            "export_price__GBP_per_kWh": export_price,
        }
    )
    _write_csv(tariff_frame, output_root / "agent.csv")

    solar_profile = _ninja_profile(source_paths["solar"], "electricity")
    annual_solar_maximum = float(solar_profile.max())
    if not np.isfinite(solar_profile).all() or annual_solar_maximum <= 0.0:
        raise ValueError("Solar source contains invalid or zero output.")
    solar_profile = solar_profile / annual_solar_maximum
    _write_csv(
        _profile_frame(
            solar_profile[None, :],
            source_ids=("oxford_pv_2023",),
            id_column="device_id",
            signal_column="solar__unitless",
        ),
        output_root / "solar.csv",
    )

    outdoor_temperature = _ninja_profile(source_paths["weather"], "t2m")
    if not np.isfinite(outdoor_temperature).all():
        raise ValueError("Weather source contains non-finite temperature.")
    _write_csv(
        _profile_frame(
            outdoor_temperature[None, :],
            source_ids=("oxford_weather_2023",),
            id_column="device_id",
            signal_column="outdoor_temp__degC",
        ),
        output_root / "heat_pump.csv",
    )

    (output_root / "manifest.json").write_text(
        json.dumps(_manifest_document(), indent=2) + "\n",
        encoding="utf-8",
    )
    (output_root / "provenance.json").write_text(
        json.dumps(
            _provenance_document(
                missing_tariff_intervals,
                residential_household_ids=residential_household_ids,
                residential_source_dates=residential_source_dates,
                residential_omitted_dates=residential_omitted_dates,
                residential_source_maxima=residential_source_maxima,
                solar_source_maximum=annual_solar_maximum,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def check_profile_library(source_root: Path, output_root: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="sageflex-realistic-default-") as temp:
        rebuilt_root = Path(temp)
        build_profile_library(source_root, rebuilt_root)
        failures: list[str] = []
        for filename in GENERATED_FILENAMES:
            tracked_path = output_root / filename
            rebuilt_path = rebuilt_root / filename
            if not tracked_path.is_file():
                failures.append(f"missing tracked file: {tracked_path}")
            elif tracked_path.read_bytes() != rebuilt_path.read_bytes():
                failures.append(f"generated bytes differ: {tracked_path}")
        if failures:
            raise SystemExit("Realistic default data check failed:\n" + "\n".join(failures))
    print(f"Realistic default data: PASSED ({len(GENERATED_FILENAMES)} files)")


def main() -> None:
    args = _arguments()
    if args.check:
        check_profile_library(args.source_root, args.output_root)
    else:
        build_profile_library(args.source_root, args.output_root)
        print(f"Wrote realistic default data: {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
