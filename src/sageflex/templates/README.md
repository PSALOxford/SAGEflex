# SAGEflex research project

Run `uv sync --locked` here. Keep the local `.sageflex/` dependency when copying the project.

Put experiment settings in `conf/` and sweep definitions in `conf/sweeps/`.
Use `data/` for input profiles and verification records. Add your own models
and learners in `devices/`, `envs/`, `networks/` and `algorithms/`.
Put entry points in `scripts/` and plotting notebooks in `visualisation/`.

Training, evaluations and sweeps write to `results/runs/`. Use `results/figures/`
and `results/tables/` for exports and `results/anchor/` for reference measurements.
