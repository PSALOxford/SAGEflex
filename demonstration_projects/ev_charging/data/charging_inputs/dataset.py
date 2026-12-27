"""Convert a daily tariff and two demand profiles into twelve days of CSV data."""

from pathlib import Path

import numpy as np
import pandas as pd

import sageflex


def prepare_profiles(config, *, print_fn=print):
    daily = pd.read_csv(Path(__file__).with_name("profiles.csv"))
    scales = [0.80, 0.90, 1.00, 0.85, 0.95, 0.90, 0.86, 0.98, 0.92, 0.84, 0.94, 0.99]
    train = Path(config.data_path).resolve()
    for folder, start, stop in ((train, 0, 9), (train.parent / "test", 9, 12)):
        folder.mkdir(parents=True)
        _write_profiles(folder, daily, scales[start:stop], start, stop)
        sageflex.verify_data(folder, config=config, interval_seconds=3600, print_fn=print_fn)
    return train


def _write_profiles(destination, daily, scales, start, stop):
    time = np.arange(len(daily) * len(scales))
    price = np.tile(daily.price_GBP_per_kWh, len(scales))
    pd.DataFrame({
        "agent_id": "site", "time_idx": time,
        "import_price__GBP_per_kWh": price, "export_price__GBP_per_kWh": 0.0,
    }).to_csv(destination / "agent.csv", index=False)
    for group, owner, profile in [
        ("demand", "device_id", daily.site_demand),
        ("distribution_demand", "network_profile_id", daily.feeder_demand),
    ]:
        demand = np.outer(scales, profile).ravel()
        pd.DataFrame({
            owner: "shared", "time_idx": time, "demand__unitless": demand,
        }).to_csv(destination / f"{group}.csv", index=False)

    sessions = pd.read_csv(Path(__file__).with_name("ev_scenarios.csv"))
    sessions = sessions.loc[(sessions.day > start) & (sessions.day <= stop)]
    hourly = sessions.loc[sessions.index.repeat(24)].reset_index(drop=True)
    pd.DataFrame({
        "device_id": hourly.device_id,
        "time_idx": 24 * (hourly.day - start - 1) + np.arange(len(hourly)) % 24,
        "arrival__h": hourly.arrival_h,
        "departure__h": hourly.departure_h,
        "init_soc__unitless": hourly.init_soc,
        "end_soc_requirement__unitless": hourly.end_soc_requirement,
    }).to_csv(destination / "charger.csv", index=False)
