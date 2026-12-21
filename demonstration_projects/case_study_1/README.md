# Compilation and worker scaling

The compilation study uses `data/distnet/`. The worker study creates its own inputs.

Run from this directory. Each project owns its configuration, lockfile,
inputs, scripts and plotting code. When copying it, include `.sageflex/`
and omit `.venv/`. Run `uv sync --locked` to create a new environment.

Edit the study parameters in `conf/config.py`.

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

The worker comparison also requires the pinned EPyMARL checkout. Install it once.

```bash
git clone https://github.com/uoe-agents/epymarl.git .cache/epymarl/epymarl
git -C .cache/epymarl/epymarl checkout cbc38c09588064eab978501d0f12c2cf58fa7fc2
git -C .cache/epymarl/epymarl apply --unidiff-zero "$PWD/data/wrappers.patch"
uv venv --python 3.10 .cache/epymarl/.venv
uv pip install --python .cache/epymarl/.venv -r .cache/epymarl/epymarl/requirements.txt
uv pip install --python .cache/epymarl/.venv "pandapower==3.4.0" "numba==0.63.1" "numpy==2.2.6"
export EPYMARL_PYTHON="$PWD/.cache/epymarl/.venv/bin/python"
```

The patch caches static action masks and delays the optional SMACLite import.
The measured CS1 comparison uses this patch; the external checkout is not tracked.
The worker also imports pandapower and Numba, which are not in the upstream
requirements. The versions above match the recorded reference environment.

## Run a new experiment

These Linux commands use the paper workstation's CPU and GPU numbers.
Adjust them to the available hardware. Reserve an idle GPU for timings.

```bash
uv sync --locked --extra benchmarks --extra cuda13-spineax
source .venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cs1=results/runs
CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 python -m scripts.run --study jit --output-dir "$cs1/jit-ec4c6cd"
CUDA_VISIBLE_DEVICES=0 taskset -c 36-51 python -m scripts.run --study epymarl-workers --gpu-only --output-dir "$cs1/workers-ec4c6cd"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu taskset -c 12-111 python -m scripts.run --study epymarl-workers --epymarl-only --output-dir "$cs1/workers-cpu-ec4c6cd"
```

Figure 5 measures six compilation boundaries on the RTX A6000 for HEMS
(10 agents), DistNetEnv (100 agents on IEEE123) and TransDistNetEnv
(1,000 agents across ten IEEE123 networks connected to the IEEE 118-bus
network). Each IEEE123 network has 100 agents and a device capacity multiplier
of 15. The ten connections replace loads at buses 2, 14, 23, 41, 50, 60, 83,
95, 106 and 118. SAGEflex scales each network's power to match the load it
replaces at baseline. Each parallel environment contains its own grid.
For TransDistNetEnv, the benchmark
copies the distribution demand multiplier to the transmission grid if the
dataset has no transmission profile. This multiplier is 1.0 throughout the
paper experiment. Only the run's input copy changes.
Use `--jit-envs TransDistNetEnv` to run the third panel alone.

All three environments use 10, 60, 120 and 240 parallel environments.
HEMS and DistNetEnv also use 480. For each batch size and seed (42–44),
we preload the same profiles for all six configurations. After one warmup,
we time three runs of ten IPPO updates from the same initial state. Each
update uses 96 steps per environment. The plot shows the mean throughput
and sample standard deviation across seeds.

The worker experiment uses the RTX PRO 5000 for SAGEflex and persistent
CPU pools of 10 and 100 workers for EPyMARL. Both commands generate the
same input files. SAGEflex uses 100 environments and native LU.

The paper measures SAGEflex throughput during training after warm-up.
For EPyMARL it divides observed transitions by the full subprocess time,
including startup. If a job reaches the 300 s limit, the count includes
transitions from the partial rollout. To include startup on both sides,
divide each run's `observed_env_transitions` by its `process_seconds`.
