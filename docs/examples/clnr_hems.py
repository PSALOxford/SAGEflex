"""Train IPPO with 24 distinct CLNR demand profiles in a fresh project.

Keep the mixed dataset local. See the CLNR and bundled dataset notices
for the sources and terms of the household, PV and tariff series.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import datasets, three_site_dispatch

config = three_site_dispatch(HEMS, IPPO, training_updates=2, num_parallel_envs=4)
config.data_path = "data/clnr_hems/train"
config.dt = 0.5
config.steps_per_environment_per_update = 48
config.validation_interval_chunks = 1
config.agent_configs = [
    dict(deepcopy(config.agent_configs[0]), agent_name=f"home_{i}") for i in range(24)
]
config.profile_assignments["assignment"]["devices"]["demand"] = "unique"
for home in config.agent_configs:
    battery, demand, solar = home["devices"]
    battery.update(capacity=10.0, end_soc_target=5.0, max_power=3.0)
    demand["peak_power_kW"] = 5.0
    solar["peak_power_kW"] = 3.0

# Use 12 days of half-hourly demand alongside the bundled tariff and PV.
profiles = np.load("data/clnr-data/demand.npy", mmap_mode="r")
train = Path(config.data_path)
for folder, days in ((train, slice(0, 9)), (train.parent / "test", slice(9, 12))):
    folder.mkdir(parents=True)
    for group in ("agent", "solar"):
        table = pd.read_csv(datasets.realistic_default() / f"{group}.csv")
        rows = table.loc[table.time_idx.between(days.start * 96, days.stop * 96 - 1)]
        half_hour = rows.loc[rows.time_idx % 2 == 0].copy()
        half_hour["time_idx"] = half_hour.time_idx // 2 - days.start * 48
        half_hour.to_csv(folder / f"{group}.csv", index=False)
    selected = profiles[:24, days].reshape(24, -1)
    pd.DataFrame({
        "time_idx": np.tile(np.arange(selected.shape[1]), len(selected)),
        "device_id": np.repeat([f"home_{i:02d}" for i in range(len(selected))], selected.shape[1]),
        "demand__unitless": selected.ravel(),
    }).to_csv(folder / "demand.csv", index=False)
    sageflex.verify_data(folder, config=config, interval_seconds=1800, independent_segment_seconds=86400)

with sageflex.build_episode_provider(config, purpose="training") as provider:
    demand_plan = provider.profile_plan.group("demand")
    assert len(set(demand_plan.source_rows)) == len(config.agent_configs)
    print(f"Assigned {len(demand_plan.source_rows)} distinct demand profiles.")

training = sageflex.train(config)
evaluation = sageflex.evaluate(training.run_directory, data_path="clnr_hems/test")
print(training.run_directory)
