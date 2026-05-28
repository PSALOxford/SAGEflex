from typing import Any

import numpy as np
import pandas as pd


def resolve_time_axis_type_and_cadence(
    manifest: dict[str, Any],
) -> tuple[str, int | pd.Timedelta]:
    time_axis = manifest["time_axis"]
    time_axis_type = str(time_axis["type"])
    if time_axis_type == "index":
        return time_axis_type, int(time_axis["step"])
    if time_axis_type == "datetime":
        return time_axis_type, pd.Timedelta(minutes=int(time_axis["frequency_minutes"]))
    raise ValueError(f"Unsupported time_axis.type [{time_axis_type}]")


def normalize_time_index(time_index: pd.Index, *, time_axis_type: str) -> pd.Index:
    if time_axis_type == "index":
        return pd.Index(pd.to_numeric(time_index, errors="raise").astype(int))
    if time_axis_type == "datetime":
        return pd.DatetimeIndex(
            pd.to_datetime(time_index, format="ISO8601", errors="raise")
        )
    raise ValueError(f"Unsupported time_axis.type [{time_axis_type}]")


def find_common_contiguous_blocks(
    time_cols: list[pd.Index],
    cadence: int | pd.Timedelta,
    min_episode_length: int,
) -> tuple[pd.Index, list[tuple[int, int]]]:
    """Find continuous common index blocks across all signals."""
    shared_index = time_cols[0]
    for col in time_cols[1:]:
        shared_index = shared_index.intersection(col)

    if shared_index.empty:
        return shared_index, []

    shared_index = shared_index.sort_values()
    if isinstance(shared_index, pd.DatetimeIndex):
        cadence = pd.Timedelta(cadence)

    diffs = np.diff(shared_index)
    is_contiguous = diffs == cadence
    bounded = np.hstack(([False], is_contiguous, [False]))
    diff_boundary = np.diff(bounded.astype(int))
    starts = np.where(diff_boundary == 1)[0]
    ends = np.where(diff_boundary == -1)[0]

    valid_blocks = []
    for start, end in zip(starts, ends):
        num_elements = end - start + 1
        if num_elements >= min_episode_length:
            valid_blocks.append((int(start), int(end + 1)))
    return shared_index, valid_blocks
