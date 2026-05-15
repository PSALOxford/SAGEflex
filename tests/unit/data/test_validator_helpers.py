"""Unit tests for internal validator helper functions."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sageflex.data.validation.validator import (
    ValidationReport,
    _format_time_value,
    _has_contiguous_run,
    _has_n_consecutive_true,
    _load_python_config_dict,
    _parse_index,
    _validate_monotonic_per_device,
    _validate_numeric_columns,
)


# ==============================================================================
# ValidationReport
# ==============================================================================

def test_validation_report_ok_is_true_with_no_errors():
    assert ValidationReport().ok is True


def test_validation_report_ok_is_false_after_add_error():
    r = ValidationReport()
    r.add_error("something went wrong")
    assert r.ok is False
    assert r.errors == ["something went wrong"]


# ==============================================================================
# _parse_index
# ==============================================================================

def test_parse_index_integer():
    assert _parse_index(3) == 3


def test_parse_index_string_integer():
    assert _parse_index("5") == 5


def test_parse_index_non_numeric_raises():
    with pytest.raises(ValueError, match="numeric"):
        _parse_index("not_a_number")


def test_parse_index_float_non_integer_raises():
    with pytest.raises(ValueError, match="integer"):
        _parse_index(1.5)


def test_parse_index_negative_raises():
    with pytest.raises(ValueError, match=">= 0"):
        _parse_index(-1)


# ==============================================================================
# _format_time_value
# ==============================================================================

def test_format_time_value_none_returns_none():
    assert _format_time_value(None) is None


def test_format_time_value_timestamp_returns_isoformat():
    ts = pd.Timestamp("2024-01-15T12:00:00")
    result = _format_time_value(ts)
    assert result == ts.isoformat()


def test_format_time_value_integer_returns_int():
    assert _format_time_value(7) == 7
    assert isinstance(_format_time_value(7), int)


def test_format_time_value_float_integer_returns_int():
    assert _format_time_value(3.0) == 3


# ==============================================================================
# _has_n_consecutive_true
# ==============================================================================

def test_has_n_consecutive_true_run_len_zero_always_true():
    assert _has_n_consecutive_true([False, False], 0) is True


def test_has_n_consecutive_true_array_too_short_false():
    assert _has_n_consecutive_true([True, True], 3) is False


def test_has_n_consecutive_true_exact_run_found():
    assert _has_n_consecutive_true([False, True, True, True, False], 3) is True


def test_has_n_consecutive_true_run_not_long_enough_false():
    assert _has_n_consecutive_true([True, True, False, True, True], 3) is False


def test_has_n_consecutive_true_all_true_satisfies_any_run_len():
    assert _has_n_consecutive_true([True] * 5, 5) is True


# ==============================================================================
# _has_contiguous_run
# ==============================================================================

def test_has_contiguous_run_n_points_zero_always_true():
    assert _has_contiguous_run(pd.Index([1, 2, 3]), expected_delta=1, n_points=0) is True


def test_has_contiguous_run_n_points_one_always_true_if_nonempty():
    assert _has_contiguous_run(pd.Index([5]), expected_delta=1, n_points=1) is True


def test_has_contiguous_run_index_too_short_false():
    assert _has_contiguous_run(pd.Index([0, 1]), expected_delta=1, n_points=3) is False


def test_has_contiguous_run_detects_contiguous_run():
    assert _has_contiguous_run(pd.Index([0, 1, 2, 3, 4]), expected_delta=1, n_points=5) is True


def test_has_contiguous_run_gap_prevents_run():
    assert _has_contiguous_run(pd.Index([0, 1, 3, 4, 5]), expected_delta=1, n_points=4) is False


# ==============================================================================
# _validate_numeric_columns
# ==============================================================================

def _make_report() -> ValidationReport:
    return ValidationReport()


def test_validate_numeric_columns_reports_nan():
    df = pd.DataFrame({"demand": [1.0, float("nan"), 1.0]})
    df.attrs["file_name"] = "demand.csv"
    report = _make_report()
    _validate_numeric_columns("demand", df, report)
    assert any("Non-numeric" in e for e in report.errors)


def test_validate_numeric_columns_reports_inf():
    df = pd.DataFrame({"demand": [1.0, float("inf"), 1.0]})
    df.attrs["file_name"] = "demand.csv"
    report = _make_report()
    _validate_numeric_columns("demand", df, report)
    assert any("Infinite" in e for e in report.errors)


def test_validate_numeric_columns_reports_negative_for_solar():
    df = pd.DataFrame({"solar": [0.5, -0.1, 0.3]})
    df.attrs["file_name"] = "solar.csv"
    report = _make_report()
    _validate_numeric_columns("solar", df, report)
    assert any("Negative" in e for e in report.errors)


def test_validate_numeric_columns_does_not_report_negative_for_price():
    df = pd.DataFrame({"import_price": [-5.0, 10.0], "export_price": [0.0, 5.0]})
    df.attrs["file_name"] = "price.csv"
    report = _make_report()
    _validate_numeric_columns("price", df, report)
    assert not any("Negative" in e for e in report.errors)


# ==============================================================================
# _validate_monotonic_per_device
# ==============================================================================

def test_validate_monotonic_no_device_id_reports_non_monotonic():
    df = pd.DataFrame({"time_parsed": [0, 2, 1, 3]})
    df.attrs["file_name"] = "sig.csv"
    report = _make_report()
    _validate_monotonic_per_device("sig", df, "index", report)
    assert any("Non-monotonic" in e for e in report.errors)


def test_validate_monotonic_no_device_id_ok_for_monotonic():
    df = pd.DataFrame({"time_parsed": [0, 1, 2, 3]})
    df.attrs["file_name"] = "sig.csv"
    report = _make_report()
    _validate_monotonic_per_device("sig", df, "index", report)
    assert report.ok


def test_validate_monotonic_with_device_id_reports_per_device():
    df = pd.DataFrame({
        "device_id": ["d0", "d0", "d0", "d1", "d1", "d1"],
        "time_parsed": [0, 1, 2, 0, 2, 1],  # d1 is non-monotonic
    })
    df.attrs["file_name"] = "sig.csv"
    report = _make_report()
    _validate_monotonic_per_device("sig", df, "index", report)
    assert any("d1" in e for e in report.errors)
    assert not any("d0" in e for e in report.errors)


# ==============================================================================
# _load_python_config_dict
# ==============================================================================

def test_load_python_config_dict_returns_dict(tmp_path):
    cfg = tmp_path / "cfg.py"
    cfg.write_text(textwrap.dedent("""
        config = {"key": "value"}
    """))
    result = _load_python_config_dict(cfg)
    assert result == {"key": "value"}


def test_load_python_config_dict_missing_config_variable_raises(tmp_path):
    cfg = tmp_path / "cfg.py"
    cfg.write_text("x = 1\n")
    with pytest.raises(ValueError, match="must define a dict variable named `config`"):
        _load_python_config_dict(cfg)


def test_load_python_config_dict_non_dict_config_raises(tmp_path):
    cfg = tmp_path / "cfg.py"
    cfg.write_text('config = "not_a_dict"\n')
    with pytest.raises(ValueError, match="must define a dict variable named `config`"):
        _load_python_config_dict(cfg)
