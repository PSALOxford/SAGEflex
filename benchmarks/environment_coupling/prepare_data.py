"""Create a short synthetic daily cycle for the network-coupling illustration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import verify_data_package


def prepare():
    # Days share a daily template. Held-out days are not a generalization test.
    destination = Path("data/coupling_illustration")
    answers = iter(("24", "60", "12", "yes", "yes", "1,2", "no", "1,2", "no", "1"))
    initialise_data_package(destination, input_fn=lambda prompt: next(answers))
    manifest = json.loads((destination / "manifest.json").read_text())
    hour = np.tile(np.arange(24), 12)
    day_scale = np.repeat([.96, .98, 1., .99, .97, 1., .98, 1., .96, .97, .99, 1.], 24)
    demand = (.45 + .25 * np.exp(-((hour - 8) / 2.5) ** 2)
              + .5 * np.exp(-((hour - 19) / 3.) ** 2)) * day_scale
    solar = np.maximum(np.sin(np.pi * (hour - 6) / 12), 0) ** 2 * day_scale
    price = np.select([hour < 6, (hour >= 17) & (hour < 21)], [.08, .40], default=.18)
    signals = {
        "agent": {"import_price": price, "export_price": price * .5},
        "demand": {"demand": demand}, "solar": {"solar": solar},
        "distribution_demand": {"demand": demand},
        "transmission_demand": {"demand": demand},
    }
    for name, group in manifest["groups"].items():
        columns = {group["id_column"]: "illustration", "time_idx": np.arange(len(hour))}
        columns.update({column: signals[name][signal] for signal, column in group["signals"].items()})
        pd.DataFrame(columns).to_csv(destination / group["file"], index=False)
    verify_data_package(destination)


if __name__ == "__main__":
    prepare()
