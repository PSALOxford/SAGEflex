# 4 · Build an EV charging project

**Main takeaways**

- Define a custom EV charger model and coordinate charging at two sites sharing a 15 kW import limit.
- Train and evaluate a custom MADDPG algorithm in the
  [EV charging project](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/ev_charging).
- Compare charging schedules, energy shortfalls at departure and hours above
  the import limit with and without the import penalty.

## 1. Create your project

Use the environment from the [installation guide](../installation.md).

```shell
sageflex init my-project --demo ev_charging
cd my-project
uv sync --locked
```

The project's `data/charging_inputs/dataset.py` writes nine days of hourly
profiles to `data/charging/train` and three to `data/charging/test`. One call to
`sageflex.verify_data("data/charging", config=config)` checks both folders
using the hourly time step and charger signals in the configuration.
Keep the local `.sageflex/` dependency with the project until the first PyPI
release. To change the inputs, edit `data/charging_inputs/ev_scenarios.csv`.
Each row records the visit times, arrival charge and minimum departure charge.
Choose a new path such as `data/charging_v2/train` in `conf/mappo.py` and run
`uv run python -m scripts.prepare_data` to prepare and verify the new profiles.

## 2. Inspect the device

Open `devices/charger.py`. Each car has a 60 kWh battery. The action ranges
from −1 (off) to +1 (7.2 kW requested). Charging is possible from arrival up to
the last interval before departure. Follow the update of stored energy in
`Charger.step` and find where the device measures the shortfall.

```{literalinclude} ../../demonstration_projects/ev_charging/devices/charger.py
:language: python
:pyobject: Charger.step
```

## 3. Set the shared limit

In `envs/charging_env.py`, `ChargingEnv` extends `DistNetEnv`. It adds the
two site meter readings to measure import against the contract. Other demand
on the distribution network still affects voltages. Compare the hour before
departure with the first hour after departure.

```{literalinclude} ../../demonstration_projects/ev_charging/envs/charging_env.py
:language: python
:pyobject: ChargingEnv.constraints
```

## 4. Choose the learner

Open `algorithms/maddpg.py`. Each actor uses its own observation. During
training, the critics use observations and actions from both sites.

Open `conf/maddpg.py`. The line `from conf.mappo import config as charging`
imports the physical settings from `conf/mappo.py` so both learners use the
same visits. The import starts at the project root even though both configs
are in `conf/`.

```{literalinclude} ../../demonstration_projects/ev_charging/conf/maddpg.py
:language: python
```

## 5. Train and evaluate

```shell
uv run sageflex train conf/maddpg.py
uv run sageflex evaluate results/runs/<run> --data-path charging/test
```

Replace `<run>` with the directory name printed by training. If you changed
the training path, pass its matching test directory, such as `charging_v2/test`.
Check departure shortfalls alongside excess import. A policy can lower
the electricity bill by delivering less energy.

## 6. Compare charging schedules

```shell
uv run --locked --extra notebooks jupyter lab visualisation/plot.ipynb
```

The notebook trains four learning-rate combinations from `conf/sweeps/maddpg.py`.
It selects on days 7–9, then evaluates on days 10–12. A second run removes
only the import penalty. Compare charging power, state of charge and hours
above 15 kW for the same visits. Inspect `results/figures/` and
`results/tables/` for the exported comparison.
