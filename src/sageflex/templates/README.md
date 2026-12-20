# SAGEflex research project

Run `uv sync --locked` here. Keep the local `.sageflex/` dependency when copying the project.

Put experiment settings in `conf/` and sweep definitions in `conf/sweeps/`.
Use `data/` for input profiles and verification records. Add your own models
and learners in `devices/`, `envs/`, `networks/` and `algorithms/`.
Put entry points in `scripts/` and plotting notebooks in `visualisation/`.

Import local modules from the project root. For example, use
`from envs.charging_env import ChargingEnv` in both a config and a sweep.

Training, evaluations and sweeps write to `results/runs/`. Use `results/figures/`
and `results/tables/` for exports and `results/anchor/` for reference measurements.
