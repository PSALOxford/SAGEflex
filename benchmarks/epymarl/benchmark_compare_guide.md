# EPyMARL comparison

## CS1 transmission scaling

The GBnetwork transmission comparison is restored under the current complete
96-step episode protocol. Its original shell entry now calls
`benchmarks/case_study_1/run.py`; `benchmarks/case_study_1/plot.ipynb` reads the
saved records without rerunning training. See
[the CS1 protocol](../case_study_1/README.md) for setup, timing boundaries, and
the differences from the historical short-rollout benchmark.

```bash
CUDA_VISIBLE_DEVICES=1 bash benchmarks/epymarl/run_transnet_scaling.sh \
  --agents 10,100,300,500,1000 \
  --n-updates 30 --sageflex-updates 2 \
  --epymarl-timeout-sec 300 --sageflex-timeout-sec 600 \
  --fixed-agent 1000 --jax-envs 10,60,120,240,480 --data-size 32
```

This command runs both population and parallel-environment scaling. Every
environment contributes96steps per update; batch size no longer shortens the
rollout to maintain960transitions. The GBnetwork task uses discrete IPPO and
is separate from CS1's continuous-action four-JIT-boundary study.

## Existing IEEE13 comparison

This guide shows how to generate the two IEEE13 benchmark figures:

```text
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```

The first figure checks whether the SAGEflex implementation matches the
EPyMARL benchmark training curve. The second figure checks how SAGEflex scales
as the number of agents grows.

## Setup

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
git -C benchmarks/epymarl/epymarl apply --unidiff-zero ../wrappers.patch
```

The external checkout is ignored, not a submodule. The tracked patch caches
Gymma's static action-availability masks and imports SMACLite only when that
environment is constructed. SAGEflex ignores the checkout and its raw training
results. Clone the public
revision and apply the patch once; no private EPyMARL commit is required.

Create an isolated Python 3.10 environment for the pinned EPyMARL benchmark:

```bash
uv venv --python 3.10 benchmarks/epymarl/.venv
uv pip install --python benchmarks/epymarl/.venv \
  -r benchmarks/epymarl/epymarl/requirements.txt
```

Sanity-check both environments:

```bash
uv run --python benchmarks/epymarl/.venv python \
  -c "import torch, sacred, gymnasium; print(torch.__version__)"
uv run python -c "import jax; print(jax.__version__)"
```

Use plain `python` for the benchmark wrapper commands below. The wrappers launch
the real EPyMARL training through its isolated uv environment and SAGEflex
training through the repository uv environment.

Prepare one verified, 15-minute dataset for both frameworks:

```bash
uv run sageflex init-data --config conf/distnet/ippo_ieee13_d5.py
uv run sageflex verify-data data/distnet --config conf/distnet/ippo_ieee13_d5.py
```

Pass `--data-path distnet` to the comparison. Each group uses its first sorted
source ID, with 4 kW demand and 3 kW solar peaks. IEEE13 also reads the
manifest's network-demand series. Complete 96-step episodes use chronological
train/validation/test membership: the last two quarters are held out.
Normalization fits training rows only. The manifest and CSV hashes are saved
in `data-protocol.json` and each result; results with another hash are not reused.
NumPy and JAX use different random-number generators, so a matching seed does
not imply identical initial perturbations or episode permutations.

## Figure 1: Training-curve comparison

Run:

```bash
python benchmarks/epymarl/compare.py --data-path distnet --network ieee13 --n-agents 5 --n-updates 100
```

This creates:

```text
benchmarks/epymarl/results/ep_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/jax_ippo_ieee13_n5_u100.npz
benchmarks/epymarl/results/ieee13_n5_u100_comparison.png
```

Interpret the panels as follows:

- It compares 5 battery agents on the IEEE13 DistNet environment.
- It compares learning behavior under matched settings. Similar final returns
  do not, by themselves, establish implementation correctness.
- The left panel shows the pre-update rollout used by each learner update.
  Point 0 is the initial policy; point `k` is collected after `k` completed
  updates. This compares learning progress at the same cadence without mixing
  in framework-specific compilation or process-startup time.
- The right panel compares process wall-clock time measured by the outer
  wrapper for both frameworks, from process launch until the result is ready.
  The SAGEflex label separates process overhead, JIT compilation, and
  learner time, but the reported speedup uses the full process time.
- The plot accepts only complete result files with the current data, matched
  fleet, return, hyperparameter, seed, hidden-size, logging-cadence, and timing
  contracts. Stale or partially written files are rejected rather than plotted.
- The SAGEflex curve is the logged `episode_return_mean` multiplied by the
  number of agents. It is not reconstructed from costs and violations.
  The IPPO runner does not record the training power-flow failure fraction.
  These records therefore do not establish that every trajectory completed
  without a solver failure; no missing failure count is replaced with zero.
- Report the measured returns and process times, including cases where either
  implementation is slower or learns less effectively.

If matching `.npz` files already exist, `compare.py` reuses them and regenerates
the plot. To rerun both frameworks:

```bash
python benchmarks/epymarl/compare.py --data-path distnet --network ieee13 --n-agents 5 --n-updates 100 --force
```

## Figure 2: Agent scaling

Run:

```bash
python benchmarks/epymarl/scale_distnet.py --data-path distnet \
  --network ieee13 \
  --agents 5,10,30,100,300,1000 \
  --n-updates 30 \
  --epymarl-timeout-sec 300 \
  --sageflex-timeout-sec 300 \
  --fixed-agent 1000 \
  --jax-envs 10,60,120,240,480
```

This creates:

```text
benchmarks/epymarl/results/distnet_scaling_ieee13.csv
benchmarks/epymarl/results/distnet_scaling_ieee13.json
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```

Interpret the panels as follows:

- The top row shows SAGEflex speedup over EPyMARL using parent-measured process
  throughput for both frameworks. Setup and SAGEflex compilation/JIT are
  included in that comparison.
- The bottom row shows SAGEflex compilation/JIT time as a diagnostic; it is not
  substituted for either framework's full process time.
- The left column shows scaling as `N_agents` increases.
- The right column fixes `N_agents=1000` and varies SAGEflex parallel env count.
  The EPyMARL baseline remains 10 parallel envs.
- If EPyMARL is too slow, the script stops it at `--epymarl-timeout-sec` and
  estimates process throughput only from its strictly validated, completed
  update history.
- SAGEflex scales per-device power and capacity down as agent count increases,
  which keeps total flexible load reasonable for the network.

The main output to use in a paper or slide is:

```text
benchmarks/epymarl/results/distnet_scaling_ieee13.png
```
