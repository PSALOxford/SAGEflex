# Three-site dispatch

Train batteries at three sites with a shared tariff. The HEMS case has a
single point of common coupling. The distribution case uses IEEE13.
The coupled case connects three IEEE13 networks to case30.

Keep the local `.sageflex/` dependency with the project. From this directory run

```sh
uv sync --locked
uv run sageflex train conf/distnet/mappo.py
uv run sageflex evaluate results/runs/<run>
uv run --locked --extra notebooks jupyter lab visualisation/plot.ipynb
```

Replace `<run>` with the directory name printed by training. Set the same
name in the plotting notebook. The notebook reads only the run you select.

Choose a configuration in `conf/hems/`, `conf/distnet/` or
`conf/transdistnet/`. Edit the settings passed to `training_case` to change
the budget. Compare the two batteries at site C in `mappo_split.py` with
shared actor weights at sites A and B in `mappo_shared.py`.

The project uses the same twelve synthetic days as the training tutorials.
The `init` command prepares the profiles. In a checkout where
`data/three_sites/` is absent, run `uv run python -m scripts.prepare_data`
from this directory before training.
