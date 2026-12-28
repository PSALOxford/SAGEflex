# Paper experiments

## Reproduce the figures

Run `sageflex init paper --demos`. In any of the five paper projects, open
`visualisation/plot.ipynb` and select **Run All**. The notebook reads the
paper measurements from `results/anchor/` and writes the figures to
`results/figures/`. No training or dataset download is required.

Each project's `results/anchor/metadata.json` records the commit used for
the measurements. CS1 records the EPyMARL CPU baseline separately.

## Run new experiments

For new training, run the following commands from the directory containing
`paper/`.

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
download if the demo already includes the profiles.

Start a fresh project for each code revision. Each project keeps its own
`.sageflex/` copy. In a source checkout, `uv run python ci/prepare_projects.py`
fills missing dependencies and inputs in place. Running it again or using
`uv sync --locked` leaves existing source copies in place. After syncing,
check the imported path with `uv run --no-sync python -c "import sageflex; print(sageflex.__file__)"`.
Keep the wheel digest and each run's source hashes alongside the measurements.
The verified profile archive is required for new training in CS1, CS3 and
CS4. The plotting notebooks can use saved measurements without it.

## Prepare offline archives

Keep the verified CS1 `distnet/` package in `profiles/`. Split the original
CS3 and CS4 packages once, preserving the final 31 days for evaluation.
For CS4 the packager generates the 8,500 per-meter PV traces before
verification. Only the resulting traces enter the project.

```shell
uv run python ci/package_benchmarks.py originals/policy_gallery --split-paper-data profiles/policy_gallery
uv run python ci/package_benchmarks.py originals/cs4_ieee8500_single_device_20261116 --split-paper-data profiles/cs4_ieee8500_single_device_20261116
uv run python ci/package_benchmarks.py profiles
uv run python ci/package_demos.py dist/demos --include-inputs
```

This verifies the profile hashes and writes each ZIP and checksum locally.
Omit `--include-inputs` to leave paper profiles out. Check redistribution
rights before sharing the inputs. See the
[release checklist](../docs/releasing.md#test-local-archives-before-publication)
for offline setup.

To package one optional dataset separately, run
`uv run python ci/package_benchmarks.py --dataset /path/to/verified/profiles`
with the verified package or the parent of its `train/` and `test/` packages. The command checks the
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

For new measurements, run `python -m scripts.run` with the options in the
project's README. Save the run under `results/runs/`, then set
`USE_ANCHOR = False` and select that run in the notebook.
