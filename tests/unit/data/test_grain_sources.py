from __future__ import annotations

import numpy as np
import pytest

from sageflex.data.grain_sources import GrainEpisodeDataSource


def _compact_signal_data() -> dict[str, dict[str, np.ndarray]]:
    return {
        "battery": {
            "demand": np.arange(16, dtype=np.float32).reshape(2, 8),
            "solar": np.arange(16, 32, dtype=np.float32).reshape(2, 8),
        },
        "heat_pump": {
            "demand": np.arange(8, dtype=np.float32).reshape(1, 8),
            "outdoor_temp": np.arange(40, 48, dtype=np.float32).reshape(1, 8),
        },
    }


def test_source_returns_nested_compact_episode() -> None:
    signal_data = _compact_signal_data()
    source = GrainEpisodeDataSource(
        signal_data=signal_data,
        episode_length=4,
        episode_ids=np.asarray([1, 0], dtype=np.int32),
    )

    assert len(source) == 2
    episode = source[0]
    assert set(episode) == {"battery", "heat_pump"}
    assert set(episode["battery"]) == {"demand", "solar"}
    assert set(episode["heat_pump"]) == {"demand", "outdoor_temp"}
    assert "outdoor_temp" not in episode["battery"]

    # A record leaf is float32 (P_type, T).
    assert episode["battery"]["demand"].dtype == np.float32
    assert episode["battery"]["demand"].shape == (2, 4)
    assert episode["heat_pump"]["outdoor_temp"].shape == (1, 4)
    np.testing.assert_array_equal(
        episode["battery"]["demand"],
        signal_data["battery"]["demand"][:, 4:8],
    )
    np.testing.assert_array_equal(
        episode["heat_pump"]["outdoor_temp"],
        signal_data["heat_pump"]["outdoor_temp"][:, 4:8],
    )


def test_source_rejects_out_of_range_item_indices() -> None:
    source = GrainEpisodeDataSource(
        signal_data=_compact_signal_data(),
        episode_length=4,
        episode_ids=np.asarray([0, 1], dtype=np.int32),
    )

    with pytest.raises(IndexError, match="out of range"):
        _ = source[-1]
    with pytest.raises(IndexError, match="out of range"):
        _ = source[len(source)]


def test_source_rejects_invalid_episode_ids() -> None:
    with pytest.raises(ValueError, match="one-dimensional integer"):
        GrainEpisodeDataSource(
            signal_data=_compact_signal_data(),
            episode_length=4,
            episode_ids=np.asarray([0.0], dtype=np.float32),
        )

    with pytest.raises(IndexError, match="out-of-range"):
        GrainEpisodeDataSource(
            signal_data=_compact_signal_data(),
            episode_length=4,
            episode_ids=np.asarray([2], dtype=np.int32),
        )


@pytest.mark.parametrize(
    ("signal_data", "message"),
    [
        (
            {"battery": {"demand": np.ones((2, 8), dtype=np.float64)}},
            "float32",
        ),
        (
            {"battery": {"demand": np.ones((2, 8, 1), dtype=np.float32)}},
            r"shape \(P, L\)",
        ),
        (
            {
                "battery": {
                    "demand": np.ones((2, 8), dtype=np.float32),
                    "solar": np.ones((1, 8), dtype=np.float32),
                }
            },
            "source count",
        ),
        (
            {
                "battery": {"demand": np.ones((2, 8), dtype=np.float32)},
                "heat_pump": {
                    "outdoor_temp": np.ones((1, 12), dtype=np.float32)
                },
            },
            "share length",
        ),
    ],
)
def test_source_rejects_invalid_compact_arrays(
    signal_data: dict[str, dict[str, np.ndarray]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        GrainEpisodeDataSource(
            signal_data=signal_data,
            episode_length=4,
            episode_ids=np.asarray([0], dtype=np.int32),
        )


def test_source_requires_episode_length_to_divide_data() -> None:
    with pytest.raises(ValueError, match="must be divisible"):
        GrainEpisodeDataSource(
            signal_data=_compact_signal_data(),
            episode_length=3,
            episode_ids=np.asarray([0], dtype=np.int32),
        )
