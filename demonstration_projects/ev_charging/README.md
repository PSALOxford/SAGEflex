# EV charging under a shared import limit

Two 60 kWh cars charge at two sites on IEEE13. Both sites share a 15 kW
import contract. Compare departure charge and import violations with MADDPG.

Run the following commands from this directory. Keep the local `.sageflex/`
dependency with the project when moving to another computer.

```sh
uv sync --locked
uv run sageflex train conf/maddpg.py
uv run sageflex evaluate results/runs/<run>
```

Replace `<run>` with the name printed by training. To try MAPPO, train
`conf/mappo.py`. For a four-point MADDPG sweep, run
`uv run sageflex sweep conf/sweeps/maddpg.py`.

## Change the experiment

- Edit the visits and tariffs in `data/charging_inputs/`. Choose a fresh
  `data_path` in `conf/mappo.py` and run `uv run python -m scripts.prepare_data`.
- Change the connection rule in `devices/charger.py` or the import limit
  and reward in `envs/charging_env.py`.
- Edit the learner in `algorithms/maddpg.py`. Its configuration inherits
  the physical settings from `conf/mappo.py`.

## Compare policies

Run `uv run --locked --extra notebooks jupyter lab visualisation/plot.ipynb`.
The notebook trains the sweep and a control without the import penalty.
It saves new figures and tables below `results/` and leaves earlier runs intact.
