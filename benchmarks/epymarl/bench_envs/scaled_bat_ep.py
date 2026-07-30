"""
Scalable N-agent battery environment (gymma interface).
Tiles the 3-battery HEMS template to any number of agents.
Registers ScaledBat{N}-v0 for N in SCALE_SIZES.
"""
from __future__ import annotations
import os, json, copy
from gymnasium.envs.registration import register
from .hems_discrete_ep import (
    HEMSBatteryEnv, _BAT,
    SUBSTATION_CAP, SUBSTATION_CAP_REVERSE,
)

SCALE_SIZES = [30, 100, 300, 1000]


def _make_bat_params(n: int) -> list:
    return [copy.deepcopy(_BAT[i % 3]) for i in range(n)]


class ScaledBatteryEnv(HEMSBatteryEnv):
    """HEMSBatteryEnv with arbitrary n_agents (tiles 3-battery template)."""
    def __init__(self, n_agents: int = 30, data_dir=None, seed: int = 42, mode: str = "train"):
        super().__init__(
            data_dir=data_dir,
            n_agents=n_agents,
            seed=seed,
            mode=mode,
            bat_params=_make_bat_params(n_agents),
            substation_cap=SUBSTATION_CAP * (n_agents / 3),
            substation_cap_reverse=SUBSTATION_CAP_REVERSE * (n_agents / 3),
        )


# ---------------------------------------------------------------------------
# Register one env id per scale size
# ---------------------------------------------------------------------------
try:
    _kws = json.loads(os.environ.get("HEMS_BATTERY_KWARGS_JSON", "{}"))
except Exception:
    _kws = {}

for _n in SCALE_SIZES:
    try:
        register(
            id=f"ScaledBat{_n}-v0",
            entry_point=__name__ + ":ScaledBatteryEnv",
            kwargs={**_kws, "n_agents": _n},
        )
    except Exception:
        pass
