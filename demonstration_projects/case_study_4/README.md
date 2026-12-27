# Million-agent coordination

The paper uses 365 training days and 31 test days at `dt = 0.25` hours.
The training job reads only `train/`. The naive baseline replays its recorded
training batches. Both policies use `test/` for the held-out comparison.

```text
data/cs4_ieee8500_single_device_20261116/
├── train/
└── test/
```

Run from this directory. Each project owns its configuration, lockfile,
inputs, scripts and plotting code. When copying it, include `.sageflex/`
and omit `.venv/`. Run `uv sync --locked` to create a new environment.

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

## Run on Isambard

The training and evaluation jobs use the same `scripts/run.py` and `conf/config.py` locally and remotely. The paper
configuration uses 120 distribution networks, 1,020,000 agents, 400 updates, 16 concurrent
environments and an episode batch of 16 on four GH200 GPUs. Its explicit
configuration uses native direct LU for training and evaluation.

Use `--config conf/config_isambard_gh200x4.py` for the paper settings.
Without `--config` the local driver uses two devices, four concurrent
environments and cuDSS. Evaluation checks the saved run identity and uses
the solver recorded at training, including cuDSS for this local default.

For the Isambard run, prepare a separate Linux ARM environment in the project
root. Use the verified CS4 dataset and the locked CUDA 12 packages. The
training node used NVIDIA driver 580.196.07 and the JAX 0.11.1 CUDA 12 plugin.

Start in a fresh CS4 project with its `.sageflex/` directory. If the two
folders above are already present, skip the download. For offline use,
set `SAGEFLEX_RESOURCES` to the directory containing the profile ZIP and
its `.sha256` file before downloading.

```bash
uv sync --locked --extra cuda12
uv run --no-sync sageflex download cs4_ieee8500_single_device_20261116
```

To prepare the split archive from the original profiles, follow the
[paper guide](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/PAPER.md#prepare-offline-archives).

The training script uses the CUDA asynchronous allocator with preallocation
off. With JAX 0.11.1, `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=true` passes large
constants as arguments to the compiled update. This allows the full batch of
16 environments to fit on four GH200 GPUs.
The second job replays the recorded batches on four GPUs. Its first worker
also evaluates both policies on each test day. Plotting requires Times New
Roman on the compute nodes. Check the font before submitting.

```bash
uv run --no-sync python -c "import visualisation.paper_style"
export SBATCH_ACCOUNT=your_slurm_account
cs4=scripts
job=$(sbatch --parsable "$cs4/run_isambard_gh200x4.sh")
job=${job%%;*}
sbatch --dependency="afterok:$job" "$cs4/evaluate_isambard_gh200x4.sh" "$job"
```

Use `results/runs/isambard-gh200x4/job-<training-job-id>/` for `RECORDS` in
the plotting notebook. For `--run` or `--resume`, use the `run_directory`
in that folder's `run.json`. It points to the saved policy and checkpoints.
The evaluation job defaults to `cs4_ieee8500_single_device_20261116/test`.
To use another 31-day dataset, append `--test-data-path <folder>` after
`"$job"`. The path is relative to the project's `data/` directory.
Keep `source_global_step__index` in `profile_clock.csv` on its original
timeline (35,040–38,015 for the paper test days). Restarting at zero
repeats the training period's solar perturbations.

Replaying the same job replaces its evaluation files. To keep an earlier
evaluation, use `--stage evaluate` with a new `--output` directory.

## Run locally

For a smaller local experiment, pass its configuration to `scripts/run.py` and choose a stage with
`--stage train`, `--stage baseline`, `--stage evaluate` or `--stage plot`.
Pass the run directory to the last three stages with `--run`.

Put the local configuration in `conf/` and set its own device IDs and
training budget. Keep generated configurations and measurements inside
this project under `results/runs/` so the saved run captures imports from
`conf/` and uses the local `data/` package.

To resume CS4 training, use the same output directory with
`--stage train --resume <saved-run>`. The run supplies its saved settings.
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

The manuscript rerun used jobs 9784678 and 9784679. Training took
6,566.48 s including runner overhead. The curve sums 6,462.17 s of
updates alone. Both exclude compilation and warmup. Compared with the
naive controller, the final policy reduced mean daily cost by 12.57%
and aggregate normalised constraint violation by 88.34%.

Four single-GPU workers replay disjoint recorded update batches.
The held-out evaluator uses one GPU. These workers
change neither the physical networks nor the recorded episode/key pairing.

For a new Slurm run, set `RECORDS` in the notebook to the job's output
directory. To plot the [paper measurements](results/anchor/59fb7be/) from
the command line, run `python -m scripts.run --stage plot --anchor --output results/figures`.
