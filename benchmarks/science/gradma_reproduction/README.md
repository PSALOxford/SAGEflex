# IEEE-123 standalone comparison

This study compares SAGEflex with the standalone GradMA repository, which is
treated as read-only, on the latter's 1000-agent IEEE-123 experiment. It
preserves SAGEflex's current chronological provider contract; learning curves
are therefore expected to be close rather than pointwise identical.

The standalone scripts include projected dual ascent. The maintained SAGEflex
configs therefore select `prdl-gradmap` and `prdl-gradma`; the shorter
`gradmap` and `gradma` catalog names use fixed penalties instead. Results below
were generated before that public identity split and remain evidence for their
source snapshots, whose numerical path is the current `prdl-` path.

The comparison uses 396 days at 15-minute resolution, reserves the final 31
days for test evaluation, and uses the standalone seed-42 heterogeneous fleet.
Both implementations run on GPU 0. Compilation, training-only, and evaluation
time are reported separately.

## Observed result

Fresh runs on an NVIDIA RTX PRO 5000 Blackwell produced:

| Algorithm | Implementation | Compile (s) | Train (s) | Held-out cost (GBP/day) | Voltage frequency | Voltage magnitude (p.u.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GradMAP | standalone | 92.93 | 820.44 | 5033.54 | 0.0249 | 0.0241 |
| GradMAP | SAGEflex | 133.19 | 797.94 | 4795.36 | 0.0521 | 0.0562 |
| GradMA | standalone | 88.58 | 2294.97 | 5193.25 | 0.0286 | 0.0331 |
| GradMA | SAGEflex | 132.02 | 3033.78 | 4972.97 | 0.0591 | 0.0571 |

Voltage magnitude is the mean per-episode cumulative raw p.u. margin. The
standalone summary stores this value divided by `0.05 * 96`; the comparison
multiplies it by 4.8 before reporting it beside SAGEflex.

SAGEflex GradMAP took 0.973 times the standalone training time; SAGEflex
GradMA took 1.322 times the standalone training time. Held-out cost differed
by -4.7% and -4.2%, respectively. Held-out voltage behavior was not reproduced
as closely. One important implementation difference is that SAGEflex rejects
forward or adjoint power-flow gradients that fail its differentiability
certificate, whereas the standalone learner has no equivalent
whole-environment gradient mask. Both evaluations carry physical state across
the same 31 chronological days; standalone begins from its nominal state,
while SAGEflex begins from its seeded reset state. The runs also use different
JAX stacks and intentionally retain their native training episode-order
contracts.

- [Learning curves](results/learning_comparison.png)
- [Held-out evaluation](results/heldout_comparison.png)
- [Representative GradMAP dispatch](results/dispatch_comparison.png)

Prepare the local ignored data package:

```console
uv run sageflex init-data --config conf/distnet/prdl_gradmap_ieee123.py
JAX_PLATFORM_NAME=cpu conda run --no-capture-output -n safeAI \
  python benchmarks/science/gradma_reproduction/prepare_data.py \
  --reference-root ~/GradMA --package-root data/gradma_ieee123
JAX_PLATFORMS=cpu uv run sageflex verify-data data/gradma_ieee123 \
  --config conf/distnet/prdl_gradmap_ieee123.py
```

The standalone repository is never used as a working directory. Reference
runs execute its scripts from an isolated directory under `/tmp`, so their
relative `models/`, `results/`, and `figures/` outputs remain outside
`~/GradMA`. The report records the unchanged tracked worktree-diff hash; this
is not presented as a full-tree byte-for-byte content manifest.

Run the current standalone programs on GPU 0 from isolated output directories:

```console
mkdir -p /tmp/gradma-reference-ieee123/gradmap
cd /tmp/gradma-reference-ieee123/gradmap
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  conda run --no-capture-output -n safeAI \
  python ~/GradMA/Network_Training_GradMAP.py \
  --method action_noise --num_agents 1000 --action_type continuous --seed 42 \
  --learning_rate 0.0005 --batch_size 500 --num_dual_iterations 20 \
  --primal_steps_per_dual 10 --ppo_epochs 80 --network_name ieee123 \
  --data_size 396 --test_prop 0.07828282828282829 \
  --lr_voltage 150 --lr_soc 150 --lr_soc_end 150 \
  --lr_heat_pump 150 --lr_heat_pump_end 150 --lr_gen 150 \
  --tr_coef 50 --clip_eps 0.03 --ent_coef 0.01 \
  --max_grad_norm 0.5 --init_log_std -2

mkdir -p /tmp/gradma-reference-ieee123/gradma
cd /tmp/gradma-reference-ieee123/gradma
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  conda run --no-capture-output -n safeAI \
  python ~/GradMA/Network_Training_GradMA.py \
  --method action_noise --num_agents 1000 --action_type continuous --seed 42 \
  --learning_rate 0.002 --batch_size 500 --num_dual_iterations 20 \
  --primal_steps_per_dual 60 --ppo_epochs 1 --network_name ieee123 \
  --data_size 396 --test_prop 0.07828282828282829 \
  --lr_voltage 150 --lr_soc 150 --lr_soc_end 150 \
  --lr_heat_pump 150 --lr_heat_pump_end 150 --lr_gen 150 \
  --ent_coef 0.01 --max_grad_norm 0.5 --init_log_std -2
```

Return to the SAGEflex repository, then train and evaluate the two matching
configs sequentially on the same GPU:

```console
cd ~/JAX
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --no-sync sageflex train conf/distnet/prdl_gradmap_ieee123.py
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --no-sync sageflex evaluate runs/<gradmap-run> --seeds 12387 \
    --mode independent
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --no-sync sageflex evaluate runs/<gradmap-run> --seeds 12387 \
    --mode chronological_carry

CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --no-sync sageflex train conf/distnet/prdl_gradma_ieee123.py
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --no-sync sageflex evaluate runs/<gradma-run> --seeds 12387 \
    --mode chronological_carry
```

The independent GradMAP report supplies only the representative first-day
dispatch; the later carry report is authoritative for held-out metrics.

Finally generate the machine-readable comparison and all three figures. The
two source arguments identify the exact dirty standalone source state used by
the reference processes; obtain them before running with:

```console
git -C ~/GradMA rev-parse HEAD
git -C ~/GradMA diff --binary | sha256sum
```

```console
uv run --no-sync python benchmarks/science/gradma_reproduction/compare.py \
  --reference-gradmap /tmp/gradma-reference-ieee123/gradmap \
  --reference-gradma /tmp/gradma-reference-ieee123/gradma \
  --sageflex-gradmap runs/<gradmap-run> \
  --sageflex-gradma runs/<gradma-run> \
  --reference-gradmap-compile-seconds <seconds> \
  --reference-gradma-compile-seconds <seconds> \
  --reference-source-commit <commit> \
  --reference-source-diff-sha256 <sha256>
```

The generated machine-readable comparison and figures live in `results/`.
They are evidence for one seed and one machine, not a general performance
claim or a promise of bitwise GPU reproducibility. The standalone dispatch
archive records network state before each transition. The comparison shifts
those network fields forward by one interval to align them with the stored
device actions; its unavailable final network interval is left blank. Its
substation signal is summed phase apparent-power magnitude in kVA, whereas
SAGEflex reports signed active power in kW, so the panels retain separate units
and scales. The representative first-day dispatch comes from separate
independent evaluation artifacts; only the 31-day metrics use chronological
state carry.
