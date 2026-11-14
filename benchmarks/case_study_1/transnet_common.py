"""Physical settings and synthetic profiles shared by the CS1 comparison."""

from pathlib import Path

import numpy as np


EPISODE_STEPS = 96
DT_HOURS = 0.25
SEED = 42
Q_OVER_P = np.float32(0.2)
PPO_EPOCHS = 10
HIDDEN_DIMS = (16, 16)
BASE_BATTERIES = np.asarray(
    [(8.0, 3.5, 4.0, 0.8), (9.0, 4.0, 4.5, 1.0),
     (7.5, 3.2, 3.75, 1.1), (8.5, 3.7, 4.25, 0.9),
     (10.0, 4.4, 5.0, 1.2)], dtype=np.float32,
)
PROTOCOL = "cs1_transnet_full_episode_v1"


def battery_parameters(num_agents: int, capacity_scaler: float) -> np.ndarray:
    """Return capacity/kW/terminal-kWh/solar-scale rows with fixed fleet size."""
    parameters = BASE_BATTERIES[np.arange(num_agents) % len(BASE_BATTERIES)].copy()
    parameters[:, :3] *= np.float32(capacity_scaler / num_agents)
    return parameters


def connection_bus_rows(bus: np.ndarray, num_agents: int) -> np.ndarray:
    """Place meters cyclically on non-slack buses in descending base-load order."""
    candidates = np.flatnonzero((bus[:, 2] > 1e-9) & (bus[:, 1] != 3))
    candidates = candidates[np.argsort(-bus[candidates, 2], kind="stable")]
    return candidates[np.arange(num_agents) % len(candidates)].astype(np.int32)


def synthetic_profiles(episode_count: int) -> dict[str, np.ndarray]:
    """Author periodic benchmark days; these are not independent real samples."""
    tariff = np.asarray(
        [0.2] * 6 + [0.6] * 2 + [0.9] * 2 + [0.6] * 2
        + [0.2] * 4 + [0.6] * 2 + [0.9] * 2 + [0.6] * 2 + [0.2] * 2,
        dtype=np.float32,
    )
    import_price = np.tile(tariff, 4)
    solar = np.zeros(EPISODE_STEPS, np.float32)
    solar[24:72] = np.sin(np.linspace(0, np.pi, 48)).astype(np.float32)
    solar[24] = solar[71] = 0.0
    solar /= solar.max()
    day = {
        "import_price": import_price,
        "export_price": import_price / np.float32(2),
        "demand": import_price * np.float32(0.75),
        "solar": solar,
    }
    return {
        name: np.broadcast_to(profile, (episode_count, EPISODE_STEPS)).copy()
        for name, profile in day.items()
    }


def load_case(path: str | Path) -> dict:
    """Load the shared MATPOWER equations without framework-specific defaults."""
    with np.load(path, allow_pickle=False) as arrays:
        return {
            "version": "2", "baseMVA": float(arrays["baseMVA"]),
            "bus": arrays["bus"].copy(), "gen": arrays["gen"].copy(),
            "branch": arrays["branch"].copy(),
        }
