# Environment coupling

Compare HEMS, DistNetEnv and TransDistNetEnv on the same three sites.

Run from this directory. Each project owns its configuration, lockfile,
inputs, scripts and plotting code. When copying it, include `.sageflex/`
and omit `.venv/`. Run `uv sync --locked` to create a new environment.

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
CUDA_VISIBLE_DEVICES=0 taskset -c 36-51 python -m scripts.run --output results/runs/ec4c6cd
```

`conf/figure4.py` defines the three matched environments. Initialisation
creates `data/coupling_illustration/` from its recipe. Use `--prepare-data`
once when starting from the source tree without these profiles. The driver
screens, trains and evaluates the policies before rendering the plots.
