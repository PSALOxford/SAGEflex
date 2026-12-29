# EV charging under a shared import limit

Two 60 kWh cars charge at two sites on IEEE13. Both sites share a 15 kW
import contract. Compare departure charge and import violations with MADDPG.

Run the following commands from this directory. Keep the local `.sageflex/`
dependency with the project when moving to another computer.

```sh
uv sync --locked
uv run sageflex train conf/maddpg.py
uv run sageflex evaluate results/runs/<run> --data-path charging/test
```

Replace `<run>` with the name printed by training. To try MAPPO, train
`conf/mappo.py`. For a four-point MADDPG sweep, run
`uv run sageflex sweep conf/sweeps/maddpg.py --test-data-path charging/test`.

The preparation script writes the hourly CSVs directly. It verifies the
first nine days in `data/charging/train` and the final three in
`data/charging/test` against the charging configuration. The last three
training days are reserved for validation.

## Change the experiment

- Edit the visits and tariffs in `data/charging_inputs/`. Choose a fresh
  `data_path` such as `data/charging_v2/train` in `conf/mappo.py` and run
  `uv run python -m scripts.prepare_data`. Evaluate with `--data-path charging_v2/test`.
- Change the connection rule in `devices/charger.py` or the import limit
  and reward in `envs/charging_env.py`.
- Edit the learner in `algorithms/maddpg.py`. Its configuration inherits
  the physical settings from `conf/mappo.py`.

## Compare policies

Run `uv run --locked --extra notebooks jupyter lab visualisation/plot.ipynb`.
The notebook trains the sweep and a control without the import penalty.
It saves new figures and tables below `results/` and leaves earlier runs intact.
