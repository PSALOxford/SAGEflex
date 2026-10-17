from __future__ import annotations

import numpy as np

from sageflex.data.grain_sources import GrainEpisodeDataSource


def _compact_signal_data() -> dict[str, dict[str, np.ndarray]]:
    return {
        "agent": {
            "import_price": np.arange(16, dtype=np.float32).reshape(2, 8),
            "export_price": np.arange(16, 32, dtype=np.float32).reshape(2, 8),
        },
        "demand": {
            "demand": np.arange(32, 48, dtype=np.float32).reshape(2, 8),
        },
        "solar": {
            "solar": np.arange(48, 56, dtype=np.float32).reshape(1, 8),
        },
        "heat_pump": {
            "outdoor_temp": np.arange(56, 64, dtype=np.float32).reshape(1, 8),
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
    assert set(episode) == {"agent", "demand", "solar", "heat_pump"}
    assert set(episode["agent"]) == {"import_price", "export_price"}
    assert set(episode["demand"]) == {"demand"}
    assert set(episode["solar"]) == {"solar"}
    assert set(episode["heat_pump"]) == {"outdoor_temp"}

    # A record leaf is float32 with shape (P_group, T).
    assert episode["agent"]["import_price"].dtype == np.float32
    assert episode["agent"]["import_price"].shape == (2, 4)
    assert episode["demand"]["demand"].shape == (2, 4)
    assert episode["solar"]["solar"].shape == (1, 4)
    assert episode["heat_pump"]["outdoor_temp"].shape == (1, 4)
    np.testing.assert_array_equal(
        episode["agent"]["import_price"],
        signal_data["agent"]["import_price"][:, 4:8],
    )
    np.testing.assert_array_equal(
        episode["heat_pump"]["outdoor_temp"],
        signal_data["heat_pump"]["outdoor_temp"][:, 4:8],
    )
