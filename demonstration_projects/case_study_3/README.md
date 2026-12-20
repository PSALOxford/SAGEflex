# Learning curves and held-out performance

Use the verified `data/policy_gallery/` profiles for new experiments.

Run from this directory. Each project owns its configuration, lockfile,
inputs, scripts and plotting code. When copying it, include `.sageflex/`
and omit `.venv/`. Run `uv sync --locked` to create a new environment.

Edit the learning matrix and environment settings in `conf/config.py`.

## Redraw the paper results

Install Times New Roman on the plotting host. Start JupyterLab with

```shell
uv run --locked --extra benchmarks --extra notebooks jupyter lab visualisation/plot.ipynb
```

Run the cells in order with this project's kernel. `USE_ANCHOR = True`
reads the selected measurements in `results/anchor/`. The notebook writes
figures to `results/figures/` and any tables to `results/tables/`.
To plot your own measurements, set `USE_ANCHOR = False` and check the paths
in the first code cell. Keep each experiment in its own `results/runs/` directory.

## Run a new experiment

These Linux commands use the paper workstation's CPU and GPU numbers.
Adjust them to the available hardware. Reserve an idle GPU for timings.

```bash
uv sync --locked --extra benchmarks --extra cuda13-spineax
source .venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cs3=results/runs
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 python -m scripts.run --phase formal --paper-rates --output "$cs3/formal-paper-ec4c6cd" --gpu 1
JAX_PLATFORMS=cpu taskset -c 72-79 python -m scripts.run --phase surrogate --output "$cs3/surrogate-ec4c6cd"
```

CS3 uses the four methods and learning rates in `PAPER_RATES` in `conf/config.py`. Each method runs three seeds in
three environments for 300 updates, followed by 31 test days. The separate
`--phase tune` command starts a new search.
