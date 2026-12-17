# Paper experiments

One directory contains one Results subsection. `run.py` declares the experiment
and calls one module per figure or table; `plot.ipynb` reads saved measurements.
Appendix tables count as outputs. Measurements shared by several outputs run
once. The common typography is in `paper_style.py`.
Each directory may also have one `config.py` when the setup is too long for
`run.py`. CS4 uses it for fleet sampling, its environment and profile mapping,
and training parameters. It is not an extra experiment entry point.
Only the current paper configuration is maintained. Temporary probes and
parameter searches are local files, not additional experiment configurations.

| Directory | Figure/table modules |
| --- | --- |
| `environment_coupling` | `learning.py`, `dispatch.py` |
| `case_study_1` | `compilation.py`, `worker_scaling.py` |
| `case_study_2` | `forward_catalogue.py`, `large_networks.py`, `distribution_forward.py`, `transmission_forward.py`, `distribution_gradient_time.py`, `transmission_gradient_time.py`, `distribution_gradient_accuracy.py`, `transmission_gradient_accuracy.py` |
| `case_study_3` | `learning_curves.py`, `held_out_metrics.py` |
| `case_study_4` | `topology.py`, `learning_curves.py`, `dispatch.py`, `held_out_metrics.py` |

The architecture diagrams are LaTeX sources in the separate `sageflex-paper`
repository. They are not experiment outputs. Tests for benchmark equations and
measurement boundaries live in `tests/benchmarks`, not in result directories.

The old `cloud`, `core_paths` and EPyMARL wrapper scripts are retired.
Historical `architecture`, `science` and `numerics` records remain because
the documentation cites them. They are not additional paper configurations.
Their original code is available at the recorded Git revisions or in frozen
source archives. The IEEE8500 import tool remains with its numerical records
because it generates the bundled network and drawing coordinates.

## Run

Run from the repository root with the project environment and solver extras
installed. The existing verified datasets are required: `coupling_illustration`,
`distnet`, `policy_gallery`, and `cs4_ieee8500_single_device_20261116`.
The environment illustration can create its synthetic dataset with
`--prepare-data`; do not pass that flag to overwrite an existing experiment's
inputs. CS1's worker comparison creates its own synthetic inputs and requires
the EPyMARL checkout at `benchmarks/epymarl/epymarl` and its Python environment.
Their paths are explicit in `case_study_1/run.py`.

For CS1, install the pinned EPyMARL checkout once:

```bash
git clone https://github.com/uoe-agents/epymarl.git benchmarks/epymarl/epymarl
git -C benchmarks/epymarl/epymarl checkout cbc38c09588064eab978501d0f12c2cf58fa7fc2
git -C benchmarks/epymarl/epymarl apply --unidiff-zero ../wrappers.patch
uv venv --python 3.10 benchmarks/epymarl/.venv
uv pip install --python benchmarks/epymarl/.venv -r benchmarks/epymarl/epymarl/requirements.txt
uv pip install --python benchmarks/epymarl/.venv "pandapower==3.4.0" "numba==0.63.1" "numpy==2.2.6"
export EPYMARL_PYTHON="$PWD/benchmarks/epymarl/.venv/bin/python"
```

The patch caches static action masks and delays the optional SMACLite import.
The measured CS1 comparison uses this patch; the external checkout is not tracked.
The worker also imports pandapower and Numba, which are not in the upstream
requirements. The versions above match the recorded reference environment.

## GPU solver setup

For the paper, use the project environment with the `benchmarks` and
`cuda13-spineax` extras. The timing process needs two cuDSS libraries.
Spineax 0.0.5 uses cuDSS 0.8.0.10. Build gpusim2grid 0.4.0 in a second
environment with cuDSS 1.0.0.35. Use the same Python version in both.
The following commands assume CUDA 13.3, Linux and Python 3.12.

```bash
uv sync --extra benchmarks --extra cuda13-spineax
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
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
export PYTHONPATH="$sim/wheel:$PYTHONPATH"
export LD_LIBRARY_PATH="$GPUSIM_PACKAGES/lightsim2grid:$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$GPUSIM_PACKAGES/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
```

Set `CUDAARCHS` to the compute capabilities of the GPUs in use. The example
covers the RTX A6000 and RTX PRO 5000 Blackwell. The benchmark checks that
the sweep uses double precision. It loads the second environment's packages
after the project environment so its libraries cannot replace JAX.

## Reproduce the figures

The plots use Times New Roman. Install the font on the plot host, including
the Isambard evaluation node, or copy licensed `.TTF` files to
`~/.local/share/fonts/sageflex-times-new-roman/`. To redraw the figures
without running the experiments, install Jupyter in the project environment
and open the notebooks from the repository root. Use the project Python kernel.

```bash
uv pip install --python .venv/bin/python jupyterlab ipykernel
.venv/bin/jupyter lab
```

Run the following commands on an idle machine. The CPU lists and GPU numbers
refer to the paper workstation. Adjust them for your machine. Use a fresh
output directory for each run and set the paths in the corresponding notebook.

```bash
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 taskset -c 36-51 python -m benchmarks.environment_coupling.run --output benchmarks/environment_coupling/results/ec4c6cd
cs1=benchmarks/case_study_1/results
CUDA_VISIBLE_DEVICES=1 taskset -c 16-31 python -m benchmarks.case_study_1.run --study jit --output-dir "$cs1/jit-ec4c6cd"
CUDA_VISIBLE_DEVICES=0 taskset -c 36-51 python -m benchmarks.case_study_1.run --study epymarl-workers --gpu-only --output-dir "$cs1/workers-ec4c6cd"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu taskset -c 12-111 python -m benchmarks.case_study_1.run --study epymarl-workers --epymarl-only --output-dir "$cs1/workers-cpu-ec4c6cd"
cs2=benchmarks/case_study_2/results/ec4c6cd
for stage in inputs external-forward external-gradient; do
  taskset -c 0-99 python -m benchmarks.case_study_2.run --output "$cs2" --stage "$stage" --timeout 7200
done
taskset -c 0-15,32-35,52-111 python -m benchmarks.case_study_2.run --output "$cs2" --stage cpu --timeout 7200
taskset -c 36-51 python -m benchmarks.case_study_2.run --output "$cs2" --stage gpu --gpu 0 --omit-cudss-joint ieee8500_multi_100:100
mapfile -t auxiliary < <(python -c 'from benchmarks.case_study_2.run import CASES; print(*(n for names in CASES.values() for n in names if n != "ACTIVSg25k"), sep="\n")')
taskset -c 36-51 python -m benchmarks.case_study_2.run --output "$cs2" --stage auxiliary --gpu 0 --timeout 7200 --cases "${auxiliary[@]}"
JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=true taskset -c 36-51 python -m benchmarks.case_study_2.run --output "$cs2" --stage auxiliary --gpu 0 --timeout 7200 --cases ACTIVSg25k
python -m benchmarks.case_study_2.run --output "$cs2" --stage plot
python -m benchmarks.case_study_2.compare_pr "$cs2"
cs3=benchmarks/case_study_3/results
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 python -m benchmarks.case_study_3.run --phase formal --paper-rates --output "$cs3/formal-paper-ec4c6cd" --gpu 1
JAX_PLATFORMS=cpu taskset -c 72-79 python -m benchmarks.case_study_3.run --phase surrogate --output "$cs3/surrogate-ec4c6cd"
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

The worker experiment
uses the RTX PRO 5000 for SAGEflex and persistent CPU pools of 10 and 100
workers for EPyMARL. Both commands generate the same input files. SAGEflex
uses 100 environments and native LU. CS3 uses the four methods and learning
rates in `case_study_3/records/formal_raw.csv`. Each method runs three seeds in
three environments for 300 updates, followed by 31 test days. The separate
`--phase tune` command starts a new search.

### Power flow timing

CS2 uses 48 distribution and 27 transmission networks at batch sizes 1 and
100. The compressed MATPOWER cases in `case_study_2/matpower` contain the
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
  repeat="benchmarks/case_study_2/results/check-ec4c6cd-$trial"
  taskset -c 0-11 python -m benchmarks.case_study_2.run --stage gpu --gpu 0 --inputs "$cs2/inputs" --output "$repeat" --batches 1 --cases ieee13 ieee123 n2_5
  taskset -c 0-11 python -m benchmarks.case_study_2.run --stage gpu --gpu 0 --inputs "$cs2/inputs" --output "$repeat" --batches 100 --cases n4_6
done
python -m benchmarks.case_study_2.run --stage plot --output "$cs2" \
  --rechecks benchmarks/case_study_2/results/check-ec4c6cd-{1,2} \
  --reference-catalogue benchmarks/case_study_2/records/2026-11-21-native-main-figures-pale-lines/comparison.json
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
`case_study_2/published/ec4c6cd` give the original and paired medians in
ms per instance. The published JSON files include these replacements.
Match on network, B, phase and method. Set forward `seconds` to
`paired_paper_ms * B / 1000` and `speedup` to `reference_100.seconds / seconds`.
Set joint `median_ms` to `paired_paper_ms * B`.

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

The paper rerun uses the archived independent CPU references for the
original 73 cases. To reuse their worker timings, pass
`--reference-catalogue benchmarks/case_study_2/records/2026-11-21-native-main-figures-pale-lines/comparison.json`
to the plot stage. A new worker measurement takes precedence.
The two ACTIVSg cases require new CPU references. A clean run of the
commands above regenerates the full catalogue.

`compare_pr` checks the order, intervals, inputs and convergence against
`docs/reproducibility/sparse-solver-timings.csv.gz`. The comparison ratio
is the replay time divided by the PR time. The per-case CSV retains
incomplete batches. The summary includes only matching, fully converged
measurements and excludes joint ACTIVSg results because the PR used
a different scalar objective for those two networks.

## CS4 local and remote

CS4 uses the same `run.py` and `config.py` locally and remotely. The paper
configuration uses 120 distribution networks, 1,020,000 agents, 400 updates, 16 concurrent
environments and an episode batch of 16 on four GH200 GPUs. Its explicit
configuration uses native direct LU for training and evaluation.

For the Isambard run, prepare a separate Linux ARM environment in the project
root. Use the verified CS4 dataset and the locked CUDA 12 packages. The
training node used NVIDIA driver 580.196.07 and the JAX 0.11.1 CUDA 12 plugin.

The raw CS4 profiles are distributed separately. If you have the dataset
archive, place it in `benchmarks/case_study_4/artifacts/`. From a fresh
checkout, extract only the dataset. The archive also contains older code.

```bash
archive=benchmarks/case_study_4/artifacts/sageflex-cs4-corrected-single8500-repeated120-dataset-20261116.zip
echo "5556f198761a5e398628614ace1b4ffd93a70b71e7311a543ebe26f71d032e9b  $archive" | sha256sum --check -
profiles=cs4_ieee8500_single_device_20261116
unpack=$(mktemp -d)
unzip -q "$archive" "software/data/$profiles/*" -d "$unpack"
mkdir -p data
mv "$unpack/software/data/$profiles" data/
uv sync --frozen --extra cuda12
```

The training script uses the CUDA asynchronous allocator with preallocation
off. With JAX 0.11.1, `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=true` passes large
constants as arguments to the compiled update. This allows the full batch of
16 environments to fit on four GH200 GPUs.
The second job replays the recorded batches on four separate GPUs. The first
worker also evaluates the final policy and naive controls on each test day.

```bash
cs4=benchmarks/case_study_4
job=$(sbatch --parsable "$cs4/run_isambard_gh200x4.sh")
sbatch --dependency="afterok:$job" "$cs4/evaluate_isambard_gh200x4.sh" "$job"
```

Use the two job scripts above to reproduce the paper. For a smaller local
experiment, pass its configuration to `run.py` and choose a stage with
`--stage train`, `--stage baseline`, `--stage evaluate` or `--stage plot`.
Pass the run directory to the last three stages with `--run`.

Use `--config <path.py>` for an explicit local configuration; that file defines
its device IDs and training budget. There is no second local or cloud training
implementation. Small validation configurations and their outputs belong in
`/tmp` or an ignored results directory, not in the paper's maintained sources.

To resume CS4 training, use the same output directory and configuration,
with `--stage train --resume <saved-run>` (and the same `--config`, if supplied).
This calls SAGEflex's
existing checkpoint resume path; it does not change the training budget or
repair incompatible inputs. The run must be unfinished; a completed run has
nothing to resume. The other entries can select experiment subsets;
they do not yet have a general resume flag.

The new CS4 learning curve uses exact recorded episode IDs and keys for the
naive baseline. It displays each update without smoothing. Its time coordinate
sums the native runner's recorded update intervals, including data reads,
episode/key records and state transfers but excluding later checkpoint
and metric publication, construction and compilation. Missing paired observations
remain gaps, not interpolated values. The held-out table uses all 31 test days;
dispatch displays days 8, 17 and 25. Training and evaluation use native LU.
The training job is 9485590 and the dependent evaluation job is 9485591.
Four single-GPU workers replay disjoint recorded update batches.
The held-out evaluator uses one GPU. These workers
change neither the physical networks nor the recorded episode/key pairing.

## Saved results

CS4's selected paper records are in `case_study_4/published/isambard-20261216`,
including the current scores, actual training batches and matched naive costs.
The byte-identical sampled fleet is shared at `published/training/fleet-sampling.npz`.
Earlier ARC records and the preceding GH200 records are preserved unchanged;
they are historical measurements and are no longer the default plot input. The old `multi_gpu` directory is ignored and
retains local experiments only. Its results and running remote jobs are not
deleted or modified by this source reorganization.

Other published records and source archives remain at their existing paths.
They describe the source and hardware that produced them; a newer implementation
does not retroactively validate an older measurement. New outputs remain
separate and ignored until selected for publication.

Each `plot.ipynb` reads the selected measurements by default. The environment
illustration and CS1–3 use `published/ec4c6cd` in their own directories.
Set `USE_PAPER_RECORDS = False` in a notebook to draw its new run instead.
For CS4, set `RECORDS` to the output of the two Slurm jobs and use the fleet
from that directory. The plots do not need the million-agent checkpoint.
The ICML figures and appendix tables go to `results/icml-single-column`.
CS2 also writes `paper-summary.json` with unrounded speedups and overheads.

Large checkpoints, raw profile banks, caches and console logs are not tracked.
Small published measurements, figures and source archives are tracked as
explicit exceptions to the output ignore rules. Tests and new runs never
overwrite those selected records.
