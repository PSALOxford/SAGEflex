# Paper experiments

Run `sageflex init paper --demos` in the directory containing
`sageflex-inputs-1.0.0.zip`. You can also request one experiment with
`sageflex init study --demo case_study_2`. Each project keeps its own
configuration, inputs, results and local dependency.

For a checkout, run `uv run python ci/prepare_projects.py` once from the
repository root to populate missing dependencies and inputs in place.
The verified profile archive is required for new training in CS1, CS3 and
CS4. The plotting notebooks can use saved measurements without it.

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
SHA-256 sidecar. Use this for an approved household dataset or for the
CS4 profiles alone. Extract the folder into the project's `data/` directory.
Keep its source terms with the files.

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
