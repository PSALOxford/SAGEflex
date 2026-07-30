"""Unit tests for the preprocessing pipeline helper functions."""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from sageflex.data.validation.preprocessing import (
    PreprocessContext,
    _resample_index_signal_df,
    _step_resample_to_episode_length,
    _step_synthesize_demand_from_price_solar,
    apply_preprocessing_pipeline,
    register_preprocess_step,
)


class _Report:
    def __init__(self):
        self.errors: list[str] = []

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)


def _ctx(**kwargs) -> PreprocessContext:
    defaults = dict(
        manifest={"episode_length": 4},
        time_axis_type="index",
        signal_config={"sig": {"numeric_columns": ["value"]}},
    )
    defaults.update(kwargs)
    return PreprocessContext(**defaults)


# ==============================================================================
# _resample_index_signal_df — error paths
# ==============================================================================

def _simple_df(n_rows=4, value=1.0) -> pd.DataFrame:
    df = pd.DataFrame({"time": range(n_rows), "value": [value] * n_rows})
    df.attrs["file_name"] = "sig.csv"
    return df


def test_resample_reports_error_for_non_positive_source_steps():
    report = _Report()
    _resample_index_signal_df(
        "sig", _simple_df(),
        source_steps_per_day=0,
        target_steps_per_day=4,
        value_cols=["value"],
        report=report,
    )
    assert any("positive source/target" in e for e in report.errors)


def test_resample_reports_error_for_non_positive_target_steps():
    report = _Report()
    _resample_index_signal_df(
        "sig", _simple_df(),
        source_steps_per_day=4,
        target_steps_per_day=0,
        value_cols=["value"],
        report=report,
    )
    assert any("positive source/target" in e for e in report.errors)


def test_resample_reports_error_for_non_numeric_time():
    df = pd.DataFrame({"time": ["a", "b", "c", "d"], "value": [1.0] * 4})
    df.attrs["file_name"] = "sig.csv"
    report = _Report()
    _resample_index_signal_df(
        "sig", df,
        source_steps_per_day=4,
        target_steps_per_day=4,
        value_cols=["value"],
        report=report,
    )
    assert any("non-numeric time" in e for e in report.errors)


def test_resample_reports_error_for_non_divisible_row_count():
    report = _Report()
    _resample_index_signal_df(
        "sig", _simple_df(n_rows=5),
        source_steps_per_day=4,
        target_steps_per_day=4,
        value_cols=["value"],
        report=report,
    )
    assert any("not divisible" in e for e in report.errors)


def test_resample_reports_error_for_nan_in_value_column():
    df = pd.DataFrame({"time": [0, 1, 2, 3], "value": [1.0, float("nan"), 1.0, 1.0]})
    df.attrs["file_name"] = "sig.csv"
    report = _Report()
    _resample_index_signal_df(
        "sig", df,
        source_steps_per_day=4,
        target_steps_per_day=4,
        value_cols=["value"],
        report=report,
    )
    assert any("non-numeric values" in e for e in report.errors)


# ==============================================================================
# _step_resample_to_episode_length — error paths
# ==============================================================================

def test_step_resample_reports_error_for_non_index_time_axis():
    report = _Report()
    ctx = _ctx(time_axis_type="datetime")
    _step_resample_to_episode_length({}, step_config={}, ctx=ctx, report=report)
    assert any("index time axis" in e for e in report.errors)


def test_step_resample_reports_error_when_source_map_not_a_dict():
    report = _Report()
    ctx = _ctx(time_axis_type="index")
    _step_resample_to_episode_length(
        {}, step_config={"source_steps_per_day": "bad"}, ctx=ctx, report=report
    )
    assert any("source_steps_per_day object" in e for e in report.errors)


# ==============================================================================
# _step_synthesize_demand_from_price_solar — error paths
# ==============================================================================

def _price_df() -> pd.DataFrame:
    return pd.DataFrame({
        "time": [0, 1], "device_id": ["d0", "d0"],
        "import_price": [10.0, 20.0],
    })


def _solar_df() -> pd.DataFrame:
    return pd.DataFrame({
        "time": [0, 1], "device_id": ["d0", "d0"],
        "solar": [0.5, 0.8],
    })


def test_synth_demand_reports_error_when_price_missing():
    report = _Report()
    _step_synthesize_demand_from_price_solar(
        {"solar": _solar_df()}, step_config={}, ctx=_ctx(), report=report
    )
    assert any("import_price" in e and "solar" in e for e in report.errors)


def test_synth_demand_reports_error_when_solar_missing():
    report = _Report()
    _step_synthesize_demand_from_price_solar(
        {"import_price": _price_df()}, step_config={}, ctx=_ctx(), report=report
    )
    assert any("import_price" in e and "solar" in e for e in report.errors)


def test_synth_demand_reports_error_when_device_id_missing():
    price = pd.DataFrame({"time": [0, 1], "import_price": [10.0, 20.0]})
    solar = pd.DataFrame({"time": [0, 1], "solar": [0.5, 0.8]})
    report = _Report()
    _step_synthesize_demand_from_price_solar(
        {"import_price": price, "solar": solar},
        step_config={},
        ctx=_ctx(),
        report=report,
    )
    assert any("device_id" in e for e in report.errors)


def test_synth_demand_reports_error_when_merge_empty():
    price = pd.DataFrame({"time": [0], "device_id": ["d0"], "import_price": [10.0]})
    solar = pd.DataFrame({"time": [1], "device_id": ["d1"], "solar": [0.5]})
    report = _Report()
    _step_synthesize_demand_from_price_solar(
        {"import_price": price, "solar": solar},
        step_config={},
        ctx=_ctx(),
        report=report,
    )
    assert any("no overlapping" in e.lower() for e in report.errors)


def test_synth_demand_reports_error_when_max_import_price_nonpositive():
    price = pd.DataFrame({"time": [0, 1], "device_id": ["d0", "d0"], "import_price": [0.0, 0.0]})
    report = _Report()
    _step_synthesize_demand_from_price_solar(
        {"import_price": price, "solar": _solar_df()},
        step_config={},
        ctx=_ctx(),
        report=report,
    )
    assert any("positive max import_price" in e for e in report.errors)


def test_synth_demand_reports_error_when_min_factor_exceeds_max_factor():
    report = _Report()
    _step_synthesize_demand_from_price_solar(
        {"import_price": _price_df(), "solar": _solar_df()},
        step_config={"randomize": True, "min_factor": 1.5, "max_factor": 0.5},
        ctx=_ctx(),
        report=report,
    )
    assert any("min_factor" in e for e in report.errors)


# ==============================================================================
# register_preprocess_step
# ==============================================================================

def test_register_preprocess_step_empty_name_raises():
    with pytest.raises(ValueError, match="non-empty"):
        register_preprocess_step("", lambda **_: _)


# ==============================================================================
# apply_preprocessing_pipeline
# ==============================================================================

def test_apply_preprocessing_pipeline_returns_unchanged_when_no_preprocessing():
    dfs = {"sig": _simple_df()}
    result = apply_preprocessing_pipeline(
        dfs, manifest={}, time_axis_type="index",
        signal_config={}, report=_Report(),
    )
    assert result is dfs


def test_apply_preprocessing_pipeline_reports_error_when_preprocessing_not_a_dict():
    report = _Report()
    apply_preprocessing_pipeline(
        {}, manifest={"preprocessing": "bad"}, time_axis_type="index",
        signal_config={}, report=report,
    )
    assert any("must be an object" in e for e in report.errors)


def test_apply_preprocessing_pipeline_reports_error_when_pipeline_key_missing():
    report = _Report()
    apply_preprocessing_pipeline(
        {}, manifest={"preprocessing": {}}, time_axis_type="index",
        signal_config={}, report=report,
    )
    assert any("pipeline is required" in e for e in report.errors)


def test_apply_preprocessing_pipeline_reports_error_when_pipeline_not_a_list():
    report = _Report()
    apply_preprocessing_pipeline(
        {}, manifest={"preprocessing": {"pipeline": "bad"}},
        time_axis_type="index", signal_config={}, report=report,
    )
    assert any("must be a list" in e for e in report.errors)


def test_apply_preprocessing_pipeline_reports_error_when_step_not_a_dict():
    report = _Report()
    apply_preprocessing_pipeline(
        {}, manifest={"preprocessing": {"pipeline": ["not_a_dict"]}},
        time_axis_type="index", signal_config={}, report=report,
    )
    assert any("must be a dictionary" in e for e in report.errors)


def test_apply_preprocessing_pipeline_reports_error_when_step_name_missing():
    report = _Report()
    apply_preprocessing_pipeline(
        {}, manifest={"preprocessing": {"pipeline": [{"no_name_key": True}]}},
        time_axis_type="index", signal_config={}, report=report,
    )
    assert any("missing non-empty field [name]" in e for e in report.errors)


def test_apply_preprocessing_pipeline_reports_error_for_unknown_step():
    report = _Report()
    apply_preprocessing_pipeline(
        {}, manifest={"preprocessing": {"pipeline": [{"name": "nonexistent_step"}]}},
        time_axis_type="index", signal_config={}, report=report,
    )
    assert any("Unsupported preprocessing step" in e for e in report.errors)
