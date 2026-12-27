# Learning curves and held-out performance

Use the verified `data/policy_gallery/` profiles for new experiments.

Run from this directory. Each project owns its configuration, lockfile,
inputs, scripts and plotting code. When copying it, include `.sageflex/`
and omit `.venv/`. Run `uv sync --locked` to create a new environment.

Edit the learning matrix and environment settings in `conf/config.py`.

## Reproduce the paper figures

Install Times New Roman on the plotting host. Start JupyterLab with

```shell
uv run --locked --extra benchmarks --extra notebooks jupyter lab visualisation/plot.ipynb
```

Select **Run All**. The notebook reads the paper measurements from
`results/anchor/59fb7be/` and writes figures to `results/figures/`
and tables to `results/tables/`.
To plot your own run, set `USE_ANCHOR = False` and select the run under
`results/runs/`.

## Run a new experiment

These Linux commands use the paper workstation's CPU and GPU numbers.
Adjust them to the available hardware. Reserve an idle GPU for timings.

```bash
uv sync --locked --extra benchmarks --extra cuda13-spineax
source .venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cs3=results/runs
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 python -m scripts.run --phase formal --paper-rates --output "$cs3/formal" --gpu 1
JAX_PLATFORMS=cpu taskset -c 72-79 python -m scripts.run --phase surrogate --output "$cs3/surrogate"
```

CS3 uses the four methods and learning rates in `PAPER_RATES` in `conf/config.py`. Each method runs three seeds in
three environments for 300 updates, followed by 31 test days. The separate
`--phase tune` command starts a new search.
