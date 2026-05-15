# Benchmark Compare Guide

This guide reproduces the IEEE13 N=5 SAGEflex vs EPyMARL comparison plot, for
example:

```text
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
```

The main example here is:

- 5 battery agents on IEEE13.
- 100 gradient updates.
- 10 parallel envs.
- 96 env steps per update.
- EPyMARL uses the `epymarl` conda env.
- SAGEflex uses `uv`.
- SAGEflex total time includes compilation/JIT.

## Files

Main files:

```text
benchmarks/epymarl/bench_envs/distnet_discrete_ep.py
conf/ippo_ieee13_d5.py
benchmarks/epymarl/compare.py
benchmarks/epymarl/scale_distnet.py
benchmarks/epymarl/plot_ieee13_n5.py
benchmarks/epymarl/run_benchmark.py
```

Result files:

```text
benchmarks/epymarl/results/ep_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/jax_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
```

## Run From Repo Root

All commands below assume:

```bash
cd ~/JAX
```

## 1. Sanity Check Environments

Check EPyMARL conda env:

```bash
conda run -n epymarl python -c "import sys; print(sys.executable); import torch; print(torch.__version__)"
```

Check SAGEflex uv env:

```bash
uv run python -c "import sys; print(sys.executable); import jax; print(jax.__version__)"
```

## 2. Recommended One-Command Run

For normal use, specify only network, number of agents, and number of updates:

```bash
python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100
```

Arguments:

```text
--network ieee13
    Benchmark network. Currently this guide supports ieee13.

--n-agents 5
    Number of agents for this benchmark. Currently ieee13 supports 5 agents.
    This must match the actual EPyMARL env and SAGEflex config.

--n-updates 100
    Number of gradient updates to run.
    This is the main training-length knob.
```

This command automatically:

```text
1. runs EPyMARL in the epymarl conda env,
2. runs SAGEflex through uv,
3. saves both result npz files with matching names,
4. plots the comparison png,
5. refuses to plot if EPyMARL and SAGEflex have different n_updates.
```

For `--network ieee13 --n-agents 5 --n-updates 100`, it creates:

```text
benchmarks/epymarl/results/ep_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/jax_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
```

If matching `.npz` files already exist, `compare.py` skips those training runs
and regenerates the plot. To force rerun both frameworks:

```bash
python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100 --force
```

Run `compare.py` with plain `python`, not `uv run python`. The script invokes
`uv` internally only for the SAGEflex step.

## Manual EPyMARL Step

EPyMARL actual training runs in the `epymarl` conda environment.

The command below starts from plain `python` only as a lightweight benchmark
launcher. That outer Python process imports `benchmarks.epymarl.run_benchmark`,
starts the timer, calls `_run_epymarl(...)`, and saves the returned `.npz`.

Inside `_run_epymarl(...)`, the real EPyMARL training subprocess is launched as:

```text
conda run -n epymarl python benchmarks/epymarl/run_epymarl.py ...
```

So the environment split is:

```text
outer launcher / timing / npz save: plain python
actual EPyMARL training:           conda run -n epymarl python
SAGEflex training:                 uv run python
```

Do not use `uv run python` for the EPyMARL launcher command. In this repo it can
leak `.venv` paths into the conda subprocess, and then EPyMARL may fail to import
PyTorch.

Command:

```bash
python -c "from benchmarks.epymarl.run_benchmark import _run_epymarl, _save; h = _run_epymarl('DistNetBattery-v0', 5, 30, 'ippo_ns'); _save('ep_ippo_ieee13_n5_smoke', h)"
```

Expected output file:

```text
benchmarks/epymarl/results/ep_ippo_ieee13_n5_smoke.npz
```

On the current machine, this smoke run took about:

```text
98.1s total
3.27s/update
```

## Manual SAGEflex Step

Command:

```bash
uv run python -c "from benchmarks.epymarl.run_benchmark import _run_sageflex, _save; h = _run_sageflex(5, 30, 'ippo_ieee13_d5'); _save('jax_ippo_ieee13_n5_smoke', h)"
```

Expected output file:

```text
benchmarks/epymarl/results/jax_ippo_ieee13_n5_smoke.npz
```

On the current machine, this smoke run took about:

```text
17.18s total = 4.04s training + 13.14s compilation/JIT
0.573s/update including compilation/JIT
```

## Command Arguments

EPyMARL command:

```python
_run_epymarl('DistNetBattery-v0', 5, 30, 'ippo_ns')
```

Argument meaning:

```text
'DistNetBattery-v0'
    The Gymnasium env id that EPyMARL will create.
    It is registered by benchmarks/epymarl/bench_envs/distnet_discrete_ep.py.

5
    Benchmark metadata for "N=5 agents".
    This value is printed and saved into the result npz as n_agents.
    For this specific DistNetBattery-v0 benchmark, the actual 5-agent env is
    defined inside benchmarks/epymarl/bench_envs/distnet_discrete_ep.py.
    Do not change only this number if you want a different number of agents.

30
    Number of gradient updates.
    This is the main knob for "training steps" in this guide.
    With N_ENVS=10 and N_STEPS=96, 30 updates means:
        30 * 10 * 96 = 28,800 environment transitions.

'ippo_ns'
    EPyMARL algorithm config name.
    Here `ns` means non-shared policy, which is closer to SAGEflex IPPO than
    EPyMARL's shared-policy IPPO config.
    This is not a SAGEflex config file.
```

SAGEflex command:

```python
_run_sageflex(5, 30, 'ippo_ieee13_d5')
```

Argument meaning:

```text
5
    Requested/metadata number of agents for this benchmark run.
    The actual SAGEflex agents are defined by conf/ippo_ieee13_d5.py.
    In this benchmark they match: 5 requested agents and 5 agents in the config.

30
    Number of gradient updates.
    It should match the EPyMARL update count for a fair comparison.

'ippo_ieee13_d5'
    SAGEflex Python config module.
    It points to conf/ippo_ieee13_d5.py.
    This file defines the IEEE13 feeder, 5 discrete battery agents, battery
    parameters, and net_index placements.
```

Important: changing the `5` argument alone does not create a new N-agent
environment. For a different number of agents, update the actual env/config:

```text
EPyMARL actual env:
    benchmarks/epymarl/bench_envs/distnet_discrete_ep.py

SAGEflex actual config:
    conf/ippo_ieee13_d5.py
```

Then pass the same N into `_run_epymarl(...)` and `_run_sageflex(...)` so the
saved metadata and printed labels match the actual env.

The `_save(...)` tag controls only the result filename. For example:

```python
_save('ep_ippo_ieee13_n5_smoke', h)
```

creates:

```text
benchmarks/epymarl/results/ep_ippo_ieee13_n5_smoke.npz
```

## Training Steps

In this benchmark, you usually specify training length by changing the number of
gradient updates.

The default smoke command uses:

```text
n_updates = 30
N_ENVS    = 10
N_STEPS   = 96
```

These constants are defined in:

```text
benchmarks/epymarl/run_benchmark.py
```

The total number of environment transitions is:

```text
total_env_steps = n_updates * N_ENVS * N_STEPS
```

So:

```text
30 updates  -> 30  * 10 * 96 = 28,800 env steps
100 updates -> 100 * 10 * 96 = 96,000 env steps
300 updates -> 300 * 10 * 96 = 288,000 env steps
```

For EPyMARL, `_run_epymarl(...)` converts `n_updates` into EPyMARL's `t_max`:

```python
t_max = n_updates * N_ENVS * N_STEPS - 1
```

The `-1` is intentional because EPyMARL's loop condition is inclusive. It makes
the run log exactly `n_updates` training points.

## Manual Plot Step

Normally `compare.py` runs the plot step for you. If you only want to replot
existing `.npz` files, pass explicit result tags. The tags are the `.npz`
filenames without the `.npz` suffix:

```bash
python benchmarks/epymarl/plot_ieee13_n5.py \
  --ep-tag ep_ippo_ieee13_n5_u100 \
  --jax-tag jax_ippo_ieee13_n5_u100 \
  --out ieee13_n5_u100_comparison.png
```

Expected output:

```text
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
```

Arguments:

```text
--ep-tag
    EPyMARL result tag under benchmarks/epymarl/results.
    Example: ep_ippo_ieee13_n5_u100 means the script reads
    benchmarks/epymarl/results/ep_ippo_ieee13_n5_u100.npz.

--jax-tag
    SAGEflex result tag under benchmarks/epymarl/results.
    Example: jax_ippo_ieee13_n5_u100 means the script reads
    benchmarks/epymarl/results/jax_ippo_ieee13_n5_u100.npz.

--out
    Output PNG filename. Relative paths are written under
    benchmarks/epymarl/results.
```

The plot script refuses to plot if EPyMARL and SAGEflex have different
`n_updates`, because mixing a 30-update EPyMARL file with a 100-update SAGEflex
file makes the timing and return comparison invalid.

The plot uses this convention:

- Left panel: training return vs training time.
- Left panel SAGEflex time excludes compilation/JIT.
- Left panel first real logged return point is shifted to time 0.
- Right panel: end-to-end wall-clock time.
- Right panel SAGEflex time includes compilation/JIT.

## 5. Quick Result Check

For the 100-update one-command run:

```bash
python -c "import numpy as np; from pathlib import Path; R = Path('benchmarks/epymarl/results'); ep = np.load(R/'ep_ippo_ieee13_n5_u100.npz', allow_pickle=True); j = np.load(R/'jax_ippo_ieee13_n5_u100.npz', allow_pickle=True); print('EPyMARL updates:', int(ep['n_updates'][0])); print('SAGEflex updates:', int(j['n_updates'][0])); print('EPyMARL time:', float(ep['total_time'][0])); print('SAGEflex total:', float(j['total_time'][0])); print('SAGEflex train:', float(j['train_only_time'][0])); print('SAGEflex JIT:', float(j['jit_time'][0])); print('EPyMARL return last10:', np.asarray(ep['return_mean']).ravel()[-10:].mean()); print('SAGEflex return last10:', np.asarray(j['return_mean']).ravel()[-10:].mean())"
```

Expected approximate values from the current 100-update run:

```text
EPyMARL updates:       100
SAGEflex updates:      100
EPyMARL time:          258.5s
SAGEflex total:         25.5s
SAGEflex train:         11.5s
SAGEflex JIT:           14.0s
EPyMARL return last10:  -0.378
SAGEflex return last10: -0.388
```

## Changing Training Length

With the one-command runner, change only `--n-updates`:

For 100 updates:

```bash
python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100
```

For 300 updates:

```bash
python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 300
```

## Scaling To More Agents

Use `scale_distnet.py` for throughput scaling across many agent counts. The
main knobs are network, agent list, update count, and EPyMARL timeout:

```bash
python benchmarks/epymarl/scale_distnet.py \
  --network ieee13 \
  --agents 5,10,30,100,300,1000 \
  --n-updates 30 \
  --epymarl-timeout-sec 300 \
  --sageflex-timeout-sec 600 \
  --fixed-agent 300 \
  --jax-envs 10,60,120,240,480 \
  --data-size 32
```

This script automatically:

```text
1. scales single-device capacity/power as 80 * 5 / n_agents,
2. runs EPyMARL with a wall-clock timeout,
3. runs SAGEflex with a wall-clock timeout and records train/JIT time separately,
4. computes agent-env-steps/sec for both frameworks,
5. estimates speedup as SAGEflex throughput / EPyMARL throughput,
6. writes CSV, JSON, and a 2x2 PNG summary.
```

Outputs:

```text
benchmarks/epymarl/results/distnet_scaling_ieee13.csv
benchmarks/epymarl/results/distnet_scaling_ieee13.json
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```

The PNG contains:

```text
Top-left panel:
    SAGEflex / EPyMARL speedup as n_agents increases.
    Both frameworks use 10 parallel envs and 96 env steps per update.
    SAGEflex compilation/JIT time is excluded from this speedup.

Top-right panel:
    Fixed-agent SAGEflex env parallelism sweep.
    The example above uses fixed-agent N=300.
    EPyMARL baseline stays at 10 parallel envs.
    SAGEflex changes num_envs and uses:
        num_envstep_per_update = ceil(960 / num_envs)
    So examples are:
        10 envs  -> 96 steps/env/update  -> 960 env steps/update
        60 envs  -> 16 steps/env/update  -> 960 env steps/update
        120 envs -> 8 steps/env/update   -> 960 env steps/update
        240 envs -> 4 steps/env/update   -> 960 env steps/update
        480 envs -> 2 steps/env/update   -> 960 env steps/update
    SAGEflex compilation/JIT time is excluded from this speedup.

Bottom-left panel:
    SAGEflex compilation/JIT time as n_agents increases.

Bottom-right panel:
    SAGEflex compilation/JIT time as JAX parallel env count increases.
```

Important scaling arguments:

```text
--agents
    Comma-separated agent counts for the left speedup panel.

--fixed-agent
    Agent count used in the right env-parallelism panel.

--jax-envs
    Comma-separated SAGEflex parallel-env counts for the right panel.
    Every value must divide 960, because the script keeps total env steps per
    update fixed at 960.

--n-updates
    Number of PPO gradient updates for both panels.

--epymarl-timeout-sec
    Wall-clock cap for each EPyMARL run. If it times out, the script estimates
    throughput from completed logged updates.

--sageflex-timeout-sec
    Wall-clock cap for each SAGEflex run. If it times out before writing a
    result, the script records status=timeout and leaves speedup as NaN.

speedup_excl_jit
    CSV/JSON field used by the top row of the PNG. It is computed using only
    SAGEflex train_only_time.

speedup_estimate
    CSV/JSON field for end-to-end speedup including SAGEflex compilation/JIT.
```

For a quick smoke test:

```bash
python benchmarks/epymarl/scale_distnet.py \
  --agents 5,10 \
  --fixed-agent 10 \
  --jax-envs 10,20 \
  --n-updates 1 \
  --data-size 4 \
  --epymarl-timeout-sec 60 \
  --sageflex-timeout-sec 120 \
  --out-prefix distnet_scaling_smoke_n5_n10
```

The scaling benchmark uses `agent env-steps/sec`:

```text
agent_env_steps = completed_env_steps * n_agents
```

For each fixed `n_agents`, multiplying by `n_agents` does not change the
SAGEflex/EPyMARL speedup ratio, but it makes throughput across different agent
counts easier to interpret.

## Common Pitfalls

Do not run the EPyMARL wrapper through `uv run python`. That can leak `.venv` paths into the conda subprocess and make EPyMARL fail with:

```text
ModuleNotFoundError: No module named 'torch'
```

Use plain `python` for the EPyMARL wrapper command, and use `uv run python` only for SAGEflex.

The IEEE13 EPyMARL env is intentionally a small benchmark mirror:

- It uses `src/sageflex/networks/Network_3ph_pf.py` for NumPy power flow.
- It uses 5 battery agents.
- It places them at flattened IEEE13 phase indices `[0, 5, 14, 23, 31]`.
- It uses capacity/power scaling `80.0`, matching SAGEflex's automatic IEEE13 scaling.
- It scales static feeder load by `0.2`, matching SAGEflex DistNet.

Short runs such as `--n-updates 30` are smoke tests for runtime/return alignment,
not fully converged training benchmarks.
