# Benchmark Compare Guide

This guide shows how to generate the two IEEE13 benchmark figures:

```text
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```

The first figure checks whether the SAGEflex implementation matches the
EPyMARL benchmark training curve. The second figure checks how SAGEflex scales
as the number of agents grows.

## Setup / How To Run

Run all commands from the repo root:

```bash
cd repo_root # e.g., SAGEflex
```

If the EPyMARL code is missing after a fresh clone, clone it into the benchmark
directory and check out the pinned revision used for this benchmark:

```bash
EPYMARL_COMMIT=cbc38c09588064eab978501d0f12c2cf58fa7fc2
git clone https://github.com/uoe-agents/epymarl.git benchmarks/epymarl/epymarl
git -C benchmarks/epymarl/epymarl checkout "$EPYMARL_COMMIT"
```

[optional] If your checkout has `.gitmodules` metadata for that path, the equivalent
submodule command is:

```bash
git submodule update --init benchmarks/epymarl/epymarl
```

Create the EPyMARL conda environment:

```bash
conda create -n epymarl python=3.10 -y
conda activate epymarl
python -m pip install -r benchmarks/epymarl/epymarl/requirements.txt
```

Sanity-check both environments:

```bash
conda run -n epymarl python -c "import torch, sacred, gymnasium; print(torch.__version__)"
uv run python -c "import jax; print(jax.__version__)"
```

Use plain `python` for the benchmark wrapper commands below. The wrappers launch
the real EPyMARL training through `conda run -n epymarl ...` and the SAGEflex
training through `uv run python ...`.

## Figure 1: Training-Curve Comparison

Run:

```bash
python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100
```

This creates:

```text
benchmarks/epymarl/results/ep_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/jax_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
```

What this figure means:

- It compares 5 battery agents on the IEEE13 DistNet environment.
- It is the correctness check: SAGEflex and EPyMARL should reach similar final
  training return if the implementations match closely.
- The left panel shows training return versus training time. SAGEflex time on
  this panel excludes compilation/JIT.
- The right panel shows end-to-end wall-clock time. SAGEflex time on this panel
  includes compilation/JIT.
- The intended result is similar final training return, with SAGEflex much
  faster.

If matching `.npz` files already exist, `compare.py` reuses them and regenerates
the plot. To rerun both frameworks:

```bash
python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100 --force
```

## Figure 2: Agent Scaling

Run:

```bash
python benchmarks/epymarl/scale_distnet.py \
  --network ieee13 \
  --agents 5,10,30,100,300,1000 \
  --n-updates 30 \
  --epymarl-timeout-sec 300 \
  --sageflex-timeout-sec 300 \
  --fixed-agent 1000 \
  --jax-envs 10,60,120,240,480 \
  --data-size 32
```

This creates:

```text
benchmarks/epymarl/results/distnet_scaling_ieee13.csv
benchmarks/epymarl/results/distnet_scaling_ieee13.json
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```

![DistNet scaling benchmark](results/distnet_scaling_ieee13.png)

What this figure means:

- The top row shows SAGEflex speedup over EPyMARL using SAGEflex training-only
  time, so compilation/JIT is excluded from the speedup.
- The bottom row shows SAGEflex compilation/JIT time.
- The left column shows scaling as `N_agents` increases.
- The right column fixes `N_agents=300` and varies SAGEflex parallel env count.
  The EPyMARL baseline remains 10 parallel envs.
- If EPyMARL is too slow, the script stops it at `--epymarl-timeout-sec` and
  estimates throughput from completed updates.
- SAGEflex scales per-device power and capacity down as agent count increases,
  which keeps total flexible load reasonable for the network.

The main output to use in a paper or slide is:

```text
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```
