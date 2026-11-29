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

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python -m benchmarks.environment_coupling.run --output benchmarks/environment_coupling/results/rerun
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda taskset -c 16-31 python -m benchmarks.case_study_1.run --study jit --output-dir benchmarks/case_study_1/results/jit-a6000-rerun
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda taskset -c 12-111 python -m benchmarks.case_study_1.run --study epymarl-workers --output-dir benchmarks/case_study_1/results/workers-rerun
taskset -c 0-99 python -m benchmarks.case_study_2.run --output benchmarks/case_study_2/results/rerun --gpu 0
python -m benchmarks.case_study_3.run --phase tune --output benchmarks/case_study_3/results/tune-rerun --gpu 1
python -m benchmarks.case_study_3.run --phase formal --tuning benchmarks/case_study_3/results/tune-rerun --output benchmarks/case_study_3/results/formal-rerun --gpu 1
JAX_PLATFORMS=cpu python -m benchmarks.case_study_3.run --phase surrogate --output benchmarks/case_study_3/results/surrogate-rerun
```

Do not overlap timing experiments on the same CPU or GPU. Each experiment
retains its source identity, settings, failures and raw measurements.
The Linux CPU lists above match the original machine allocations; select available
CPUs on another host and report that allocation. The worker comparisons use
100 logical CPUs. CS1 JIT measurements use the A6000 (GPU1); its latest GPU
worker comparison uses Blackwell (GPU0), B100/E100 and native LU. The CPU
worker measurements remain historical. CS2 uses Blackwell (GPU0).
The notebooks describe the measured quantities and read completed outputs without
training or shell calls. Set their input directory to inspect a new run.

The current CS3 figures use `case_study_3/results/formal-20261128`, with
24 tuning trials in `tune-20261128` and three derivative checks in
`surrogate-20261128`. All 36 formal runs use the A6000 and logical CPUs
72–79; each completes 300 updates and a 31-day held-out test.

Each `run.py` runs the complete study by default. Use `--stage` for the
environment illustration, CS2 or CS4, `--study` for CS1, or `--phase` for CS3
to select part of it. CS1's full run writes `jit/` and `workers/`; CS3 writes
`tune/`, `formal/` and `surrogate/` below the chosen output directory.
Use `--help` to list the available stages and case selections.

## CS4 local and remote

CS4 uses the same `run.py` and `config.py` locally and remotely. The paper
configuration uses 120 feeders, 1,020,000 agents, 400 updates, 16 concurrent
environments and an episode batch of 16 on four GH200 GPUs. Its explicit
configuration uses native direct LU for training and evaluation. Inside an
allocated four-GPU node, this command runs training, the paired naive baseline,
held-out evaluation and plots:

```bash
python benchmarks/case_study_4/run.py --config benchmarks/case_study_4/config_isambard_gh200x4.py --output benchmarks/case_study_4/results/experiment
```

Inside an existing remote allocation, use `bash benchmarks/case_study_4/remote.sh <output>`.
It sets the runtime environment and calls the same entry; it does not submit
a job or allocate hardware. Extra arguments are passed to `run.py`.

Select individual stages when needed:

```bash
python -m benchmarks.case_study_4.run --stage train --config benchmarks/case_study_4/config_isambard_gh200x4.py --output benchmarks/case_study_4/results/experiment
python -m benchmarks.case_study_4.run --stage baseline --run <saved-run> --output benchmarks/case_study_4/results/experiment
python -m benchmarks.case_study_4.run --stage evaluate --run <saved-run> --output benchmarks/case_study_4/results/experiment
python -m benchmarks.case_study_4.run --stage plot --run <saved-run> --output benchmarks/case_study_4/results/experiment
```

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
dispatch displays days 8, 17 and 25. Training and evaluation use native LU. The selected training job is 8946996
and postprocessing job is 8947017, completed on 29 November 2026. Four single-GPU workers replay disjoint
recorded update batches; the held-out evaluator uses one GPU. These workers
change neither the physical networks nor the recorded episode/key pairing.

## Saved results

CS4's selected paper records are in `case_study_4/published/isambard-20261128-repeat`,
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

The environment, CS1, CS2 and CS3 notebooks read their new run directories.
Set the directory variables at the top of each notebook to select another run;
they do not silently substitute published measurements. CS4's notebook redraws the
selected GH200 measurements without loading the full million-agent policy or
dataset. Its topology uses the archived fleet samples.

Large checkpoints, raw profile banks, caches and console logs are not tracked.
Small published measurements, figures and source archives are tracked as
explicit exceptions to the output ignore rules. Tests and new runs never
overwrite those selected records.
