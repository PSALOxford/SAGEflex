# AC power flow and implicit gradients

This project includes the two MATPOWER cases and the PR 128 timing table in `data/`.

Run from this directory. Each project owns its configuration, lockfile,
inputs, scripts and plotting code. When copying it, include `.sageflex/`
and omit `.venv/`. Run `uv sync --locked` to create a new environment.

Edit `CASES`, `WARMUPS` and `REPEATS` in `conf/config.py` before starting a run.
The latter two settings control the CPU and auxiliary measurements, including
CPU gradients. The interleaved GPU protocol keeps six warmups and 30 timed
rounds to match PR 128. The main text uses one persistent CPU worker at
batch size 1 and 100 persistent workers at batch size 100. The appendix
tables and the `speedup` field in `comparison.json` use 100 workers at both
batch sizes. CPU timing includes dispatch and the return of voltages.
GPU timing ends when the result is ready on the device.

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

## GPU solver setup

For the paper, use the project environment with the `benchmarks` and
`cuda13-spineax` extras. The timing process needs two cuDSS libraries.
Spineax 0.0.5 uses cuDSS 0.8.0.10. Build gpusim2grid 0.4.0 in a second
environment with cuDSS 1.0.0.35. Use the same Python version in both.
The following commands assume CUDA 13.3, Linux and Python 3.12.

```bash
uv sync --locked --extra benchmarks --extra cuda13-spineax
source .venv/bin/activate
sim="$PWD/.cache/paper-gpusim"
uv venv --python "$PWD/.venv/bin/python" "$sim/build-env"
uv pip install --python "$sim/build-env/bin/python" scikit-build-core==1.1.2 pybind11==3.1.0 lightsim2grid==1.3.1 nvidia-cudss-cu13==1.0.0.35 cmake ninja
git clone --recursive https://github.com/Grid2op/gpusim2grid.git "$sim/source"
git -C "$sim/source" checkout dcf5390bde3f3cd8f1572ea93fa0abbd26bb36fb
git -C "$sim/source" submodule update --init --recursive
export GPUSIM_PACKAGES="$sim/build-env/lib/python3.12/site-packages"
export CUDAToolkit_ROOT=/usr/local/cuda-13.3
export CUDACXX="$CUDAToolkit_ROOT/bin/nvcc" CUDA_REAL_DOUBLE=1 GPUSIM2GRID_CUDA=13
export CMAKE_PREFIX_PATH="$GPUSIM_PACKAGES" CUDAARCHS="86-real;120-real"
PATH="$sim/build-env/bin:$CUDAToolkit_ROOT/bin:$PATH" uv pip install --python "$sim/build-env/bin/python" --target "$sim/wheel" --no-build-isolation --no-deps --config-setting "cmake.define.cudss_DIR=$sim/source/ci/cmake/cudss" "$sim/source"
export PYTHONPATH="$sim/wheel"
export LD_LIBRARY_PATH="$GPUSIM_PACKAGES/lightsim2grid:$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$GPUSIM_PACKAGES/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
```

Set `CUDAARCHS` to the compute capabilities of the GPUs in use. The example
covers the RTX A6000 and RTX PRO 5000 Blackwell. The benchmark checks that
the sweep uses double precision. It loads the second environment's packages
after the project environment so its libraries cannot replace JAX.

## Check complex voltages and gradients

Use a separate CPU process and inputs prepared locally with `--stage inputs`.
For example, from the project root on Linux run

```bash
uv sync --locked --extra benchmarks
source .venv/bin/activate
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=results/runs/accuracy
cases=(case14 case118 GBnetwork ieee13 ieee123 ieee8500)
python -m scripts.run --stage inputs --output "$run" --cases "${cases[@]}"
for case in "${cases[@]}"; do
    python -m scripts.check_phasors "$run" "$case"
done
```

Each `diagnostic-<case>.json` records the multiplier hash, convergence
counts and maxima over paired converged scenarios. The load-scale derivative
requires nonzero base loads. The unloaded `bmatrixVal` case uses separate
synthetic perturbations in the timing study. The comparison uses
pandapower's bus ordering or OpenDSS conductors mapped to energised phases.
Both sides use the same slack reference. Angles wrap to the principal
interval in radians. Complex voltages are compared in pu before the
public float32 magnitude conversion. A separate field gives the error
after conversion. The `2e-5` pu acceptance tolerance in the paper applies
to magnitudes only.

The first scenario runs both alone and in the full batch. The scalar
derivative scales all active P and Q loads together. Compare it with a
centred external difference of step `0.001`. The scaled error divides the
absolute difference by the larger of one and the absolute external
derivative. The case14 check also limits Newton to one iteration to check
failure reporting. These diagnostics do not contribute to the timings.

## Run a new experiment

These Linux commands use the paper workstation's CPU and GPU numbers.
Adjust them to the available hardware. Reserve an idle GPU for timings.

```bash
uv sync --locked --extra benchmarks --extra cuda13-spineax
source .venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cs2=results/runs/ec4c6cd
for stage in inputs external-forward external-gradient; do
  taskset -c 0-99 python -m scripts.run --output "$cs2" --stage "$stage" --timeout 7200
done
taskset -c 0-15,32-35,52-111 python -m scripts.run --output "$cs2" --stage cpu --timeout 7200
taskset -c 36-51 python -m scripts.run --output "$cs2" --stage gpu --gpu 0 --omit-cudss-joint ieee8500_multi_100:100
mapfile -t auxiliary < <(python -c 'from conf.config import CASES; print(*(n for names in CASES.values() for n in names if n != "ACTIVSg25k"), sep="\n")')
taskset -c 36-51 python -m scripts.run --output "$cs2" --stage auxiliary --gpu 0 --timeout 7200 --cases "${auxiliary[@]}"
cp "$cs2/protocol-auxiliary.json" "$cs2/protocol-aux-first.json"
JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=true taskset -c 36-51 python -m scripts.run --output "$cs2" --stage auxiliary --gpu 0 --timeout 7200 --cases ACTIVSg25k
python -m scripts.run --output "$cs2" --stage plot
python -m scripts.compare_pr "$cs2"
```

### Power flow timing

CS2 uses 48 distribution and 27 transmission networks at batch sizes 1 and
100. The compressed MATPOWER cases in `data/matpower` contain the
original ACTIVSg25k and ACTIVSg70k data and attribution. Each case uses the
specified MATPOWER starting voltages. All methods receive the same load
multipliers. CPU references use persistent pools and include dispatch and
return of the voltage arrays. The CPU and auxiliary methods use one warmup
and five timed batches.

The direct GPU comparison runs one process per network and batch on one GPU.
It checks the physical UUID and active compute processes before and after
each measurement block. Each method runs once in each of six warmup rounds
and 30 timed rounds. Call order rotates. Each call waits for its outputs.
Times exclude JIT compilation, data placement and warmup. The reported time
is the median batch time divided by the batch size.

In the first run, seven comparable medians across four network and batch
pairs differed from PR 128 by more than 30% in either direction. We repeated
both phases twice for every method in those four pairs on the same GPU.
We took the median of all 90 calls per method and phase for those pairs
before selecting the native JAX rechecks below. The original PR comparison
in `pr-comparison.csv` and `pr-summary.csv` retains the first 30 calls.

```bash
for trial in 1 2; do
  repeat="results/runs/check-ec4c6cd-$trial"
  taskset -c 0-11 python -m scripts.run --stage gpu --gpu 0 --inputs "$cs2/inputs" --output "$repeat" --batches 1 --cases ieee13 ieee123 n2_5
  taskset -c 0-11 python -m scripts.run --stage gpu --gpu 0 --inputs "$cs2/inputs" --output "$repeat" --batches 100 --cases n4_6
done
python -m scripts.run --stage plot --output "$cs2" \
  --rechecks results/runs/check-ec4c6cd-{1,2} \
  --reference-catalogue results/anchor/ec4c6cd/comparison.json
```

For 88 of 288 comparable native JAX GPU measurements, the median differed
from the original PR measurement by more than 5% in either direction.
We repeated all 33 forward and 55 joint measurements for JAX native and
cuDSS, and the 20 transmission forward measurements for both gpusim2grid
backends. Each pair compares the PR benchmark (931d18c for JAX native,
2a1b82e for cuDSS, gpusim2grid 0.4.0 for both backends) with the paper
benchmark (ec4c6cd with updated scripts) on the same RTX PRO 5000. In each
of five sets we alternated AB and BA for six warmup and 30 timed rounds.
The paper uses the current script's median over the 150 timed calls.

`native-rechecks.csv` and `backend-rechecks.csv` in
`results/anchor/ec4c6cd` give the original and paired medians in
ms per instance. The published JSON files include these replacements.
The forward records use `seconds = paired_paper_ms * B / 1000` and
`speedup = reference_100.seconds / seconds`. Joint records use
`median_ms = paired_paper_ms * B`. Keep the paired results separate from new runs.

Transmission solves receive the starting magnitudes and angles as dynamic
arguments. This prevents reuse of the first Newton factorisation. The
distribution admittance matrix is constant and retains its factors.
For each transmission batch and gpusim2grid backend, a separate continuous
sweep measures the required iteration count. The timed chunked sweep uses
the maximum count or 100 if any instance fails. Only forward solves use
gpusim2grid. The auxiliary stage measures dense Z and GMRES. It skips cases
where the dense complex Z or Y matrix alone exceeds 32 GiB. For ACTIVSg70k,
GMRES would also need 98.82 GiB for the three dense preconditioner blocks.
For ACTIVSg25k, passing large constants as arguments allowed GMRES to run
on the RTX PRO 5000. Only batch size 1 finished within the two-hour budget.
KLU encountered a nonfinite matrix on case145 at batch size 100.
The explicit omission above covers the cuDSS joint solve that exceeded device memory
in PR 128. Remove it when testing a card with more memory.

`scripts.compare_pr` compares the networks and batches measured in this run.
In `pr-comparison.csv`, a measurement with no matching PR entry has
`differences=no reference` and blank reference time and ratio. The summary
uses only matched rows with no differences. If there are none,
`pr-summary.csv` contains only the column headings.

The paper rerun uses the archived independent CPU references for the
original 73 cases. To reuse their worker timings, pass
`--reference-catalogue results/anchor/ec4c6cd/comparison.json`
to the plot stage. A new worker measurement takes precedence.
This optional comparison mixes new and reference measurements. Omit the
option to use only the new CPU measurements.

`compare_pr` checks the order, intervals, inputs and convergence against
`data/sparse-solver-timings.csv.gz`. The comparison ratio
is the replay time divided by the PR time. The per-case CSV retains
incomplete batches. The summary includes only matching, fully converged
measurements and excludes joint ACTIVSg results because the PR used
a different scalar objective for those two networks.
