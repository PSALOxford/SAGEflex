# Paper experiments

Install the wheel you want to measure. For an unpublished or offline
release, set `SAGEFLEX_RESOURCES` to the absolute directory containing the
versioned project and dataset ZIPs and their SHA-256 sidecars.

## Prepare the experiments

Run `sageflex init paper --demos` to create the independent projects.
You can redraw the reference figures immediately. For new training,
run the following commands from the directory containing `paper/`.

```sh
cd paper/case_study_1
sageflex download distnet
cd ../case_study_3
sageflex download policy_gallery
cd ../case_study_4
sageflex download cs4_ieee8500_single_device_20261116
```

Each download installs the original inputs in that project's `data/`
directory. Existing datasets are left in place. CS4 needs its own
resampled profiles. The optional `sageflex download clnr-data` provides
2,116 observed households for separate studies.

For a single case, run e.g. `sageflex init study --demo case_study_3`,
then `cd study` and `sageflex download policy_gallery`. You can skip the
download if the demo already includes the profiles or if you put
`sageflex-inputs-1.0.0.zip` in the archive directory before initialisation.

Start a fresh project for each code revision. Each project keeps its own
`.sageflex/` copy. In a source checkout, `uv run python ci/prepare_projects.py`
fills missing dependencies and inputs in place. Running it again or using
`uv sync --locked` leaves existing source copies in place. After syncing,
check the imported path with `uv run --no-sync python -c "import sageflex; print(sageflex.__file__)"`.
Keep the wheel digest and each run's source hashes alongside the measurements.
The verified profile archive is required for new training in CS1, CS3 and
CS4. The plotting notebooks can use saved measurements without it.

## Prepare offline archives

To prepare versioned archives locally, run
`uv run python ci/package_benchmarks.py /path/to/verified/profiles` first.
Then run `uv run python ci/package_demos.py dist/demos --include-inputs`.
This verifies the profile hashes and writes each ZIP and checksum locally.
Omit `--include-inputs` to leave paper profiles out. Check redistribution
rights before sharing the inputs. Set `SAGEFLEX_RESOURCES` to the absolute
archive directory to initialise projects from an offline wheel installation.

To package one optional dataset separately, run
`uv run python ci/package_benchmarks.py --dataset /path/to/verified/profiles`
with the folder containing its `verification.json`. The command checks the
file hashes and creates `sageflex-profiles-<folder>-<version>.zip` and a
SHA-256 sidecar. Use the dataset names in the table below as the folder
names. Put each pair alongside the demo archives for `sageflex download`.
The packager includes adjacent `DATA_LICENSES.md` and `provenance.json`
when present. Check both for attribution and sensitive fields before
sharing any inputs. Verification alone does not grant redistribution rights.

## Choose an experiment

| Project | New measurements | Local inputs |
| --- | --- | --- |
| [Environment coupling](environment_coupling/README.md) | Three matched environments | Generated during initialisation |
| [CS1](case_study_1/README.md) | Compilation boundaries and CPU worker scaling | `distnet` and generated worker inputs |
| [CS2](case_study_2/README.md) | Power flow and implicit gradients | Packaged networks and MATPOWER cases |
| [CS3](case_study_3/README.md) | Learning and held-out performance | `policy_gallery` |
| [CS4](case_study_4/README.md) | Million-agent coordination | `cs4_ieee8500_single_device_20261116` |

Each directory is a complete project. Start in that directory and follow
its README. Use `uv sync --locked --extra benchmarks` for a CPU environment.
GPU runs, the EPyMARL comparison and the gpusim2grid comparison require the
additional software listed in the relevant README. The four-GPU CS4 job
uses the Slurm scripts in `case_study_4/scripts/`.

## Separate reference and new results

Run `visualisation/plot.ipynb` with `USE_ANCHOR = True` to redraw the
selected historical measurements. These records describe the revisions and
hardware that produced them. This step does not train a policy or measure
current performance. For new results, run `python -m scripts.run` with the
options in the project's README, save measurements under `results/runs/`,
then set `USE_ANCHOR = False` and select the new run in the notebook.
Keep generated configs and run directories inside their project. This lets
SAGEflex preserve project imports with each checkpoint.

The source checkout also preserves earlier records, figures and source
archives in `results/anchor/`. The demo archives include only the
records used to draw the current paper. The architecture diagrams live
in the separate manuscript repository.
