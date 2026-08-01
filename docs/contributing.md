# Developer guide

## Project Structure

```
conf/                          Python config files
src/
  sageflex/
    cli.py                     Installable `sageflex` command parser
    api.py                     Dependency-light public Python functions
    experiments/
      runtime.py               Context-managed config/data/env/learner construction
      training.py              Chunked training and exact resume lifecycle
      evaluation.py            Run-directory evaluation entry point
      evaluator.py             Policy-native independent/chronological evaluator
      artifacts.py             Versioned run/checkpoint/policy/metric schemas
      provenance.py            Config, source, runtime, dataset, and shape records
      sweeps.py                Deterministic local sweep controller
      sweep_runner.py          Sweep-to-ordinary-run adapter
      tracking.py              Optional local-first W&B mirrors and sync
      schemas/                 Versioned JSON schemas
    algorithms/
      api.py                   AlgorithmEntry, Learner, and Policy contracts
      catalog.py               Exact built-in algorithm mapping
      ippo.py                  Independent PPO learner and inference policy
      primal_dual_marl.py      Primal-Dual learner and inference policy
      differentiable_hems.py   Direct-gradient HEMS example
      config.py                BaseTrainingConfig and shared fields
      util.py                  Shared JAX utilities (GAE, Gaussian helpers, etc.)
    data/
      profile_schema.py        Stable ProfileSchema and ResolvedProfilePlan contracts
      profile_manifest.py      Strict v0.2 manifest parsing and path validation
      profile_source.py        CSV validation and compact float32 source arrays
      profile_cache.py         OS user-cache persistence and portable data identity
      providers.py             Grain provider plus purpose-restricted split access
      scenario.py              Exact scenario metadata, snapshots, and iterators
      grain_sources.py         Compact exact-size Grain source
      envs/example_device_data Canonical manifest-backed example dataset
    envs/
      distnet_env.py           Distribution network environment (IEEE-13, etc.)
      hems.py                  HEMS grouped-household environment
      env_base.py              Stable environment facade
      builder.py               Host-side config, layout, batches, and numeric bounds
      kernel.py                Fixed-shape JAX reset, step, accounting, and telemetry
      types.py                 Environment buffers and transition types
      logic.py                 Static composable task-logic recipes
      device_catalog.py        Explicit device protocol and constraint metadata
      env_blocks.py            Passive and controllable physical blocks
      networks/
        api.py                 Stable NetworkBackend and NetworkStep boundary
        copper_plate.py        HEMS aggregate backend
        distribution.py        Three-phase distribution adapter
        transmission_distribution.py Coupled typed backend
      registry.py              Explicit built-in environment mapping and factory
      interface.py             Environment interface validation
    utils/
      config_loader.py         Python config file loader
    viz/
      rollouts.py              Standard rollout telemetry and plots
      grid.py                  Network-grid telemetry visualisation
      training.py              Training metric visualisation
runs/                          Authoritative versioned run bundles (generated)
sweeps/                        Local sweep parent artifacts and child runs (generated)
tests/                         pytest test suite
  unit/experiments/            Runner, resume, artifact, evaluator, sweep, tracking tests
pyproject.toml                 Project and dependency specification
environment.yml                Conda environment specification
```

## Experiment lifecycle invariants

Keep algorithm equations and experiment orchestration separate:

- a learner owns JAX state, one compiled update, policy export, and exact state
  serialization/restoration;
- the runner owns chunk cadence, checkpoints, validation, metrics, provenance,
  tracking, interruption, and resume;
- evaluation loads an inference-only policy from a validated run directory and
  never rebuilds trainer internals;
- test data is unavailable to training/model selection;
- local run/sweep artifacts are authoritative even when W&B mirroring is
  enabled.

When changing the runner or an algorithm, add a focused test for checkpoint
compatibility and, where relevant, an interrupt/resume comparison against an
uninterrupted run on the same backend. Metrics are complete JSONL records;
writers must preserve all complete lines after interruption. New artifact
fields require a schema/version decision and hash/tamper tests rather than an
unvalidated optional dictionary.

Use `chunk_updates` for normal reporting. Do not add per-environment-step or
per-update `device_get` calls to the production path; per-update synchronization
belongs only behind `debug_per_update=True`.

## Where each extension belongs

The table is a change-scope contract: a normal extension should touch the
listed files and focused tests, not unrelated runner or environment layers.

| Change | Expected implementation files | Evidence and documentation |
| --- | --- | --- |
| Experiment parameters only | one file under `conf/` | training/evaluation command and recorded run identity |
| Manifest-backed dataset | dataset `manifest.json` and group CSVs; no Python when an existing schema fits | dataset-authoring guide and data schema tests |
| Built-in device type | `envs/device_catalog.py`, its physical block in `envs/env_blocks.py`, and only the required `EnvLogic` hook | device equation, layout, JIT, accounting, and tutorial tests |
| Task state, action, observation, reward, constraint, or step logic | one immutable recipe in `envs/logic.py` or a config-local module | focused task-logic test and customization tutorial |
| Network backend | one implementation under `envs/networks/` and the explicit mapping in `envs/registry.py` | backend contract, trusted numerical case, config, and tutorial |
| Algorithm | one module under `algorithms/` and one explicit entry in `algorithms/catalog.py` | learner/policy, checkpoint, resume, evaluation, and algorithm guide |
| Public artifact field | `experiments/artifacts.py`, its versioned JSON schema, and the producing/reading boundary | round-trip, tamper, migration decision, and artifact docs |

Start with {doc}`custom-environment` or {doc}`custom-algorithm`; both show the
exact contract before framework-level changes are needed.

## Setup

Install the package with all development dependencies:

```shell
uv sync --group dev --group docs
```

Install the pre-commit hooks (runs automatically on every `git commit`):

```shell
uvx pre-commit install
```

The hooks check for trailing whitespace, missing end-of-file newlines, valid YAML, and accidentally committed large files.

To run the hooks manually across the whole repository without committing:

```shell
uvx pre-commit run --all-files
```

## CI scripts

All scripts live in `ci/`. The commands below assume the repository root;
`run_notebooks.sh` and `build_docs.sh` also locate that root when invoked by an
absolute path, while `tests.sh` intentionally uses the caller's project.

### Tests

```shell
./ci/tests.sh
```

Runs the unit test suite with `pytest -vv`. Tests are discovered from `tests/unit/`.

Optional manual checks and longer benchmark experiments are documented in the
repository's
[`tests/manual/README.md`](https://github.com/PSALOxford/SAGEflex/blob/main/tests/manual/README.md).
These scripts are not part of the default CI test suite.

### Notebook tests

```shell
./ci/run_notebooks.sh
```

Executes every tutorial notebook under `docs/tutorials/` using
[nbmake](https://github.com/treebeardtech/nbmake) and fails if any cell raises
an error. Timeout is 30 minutes per notebook. Requires the `nbmake` package
(installed automatically via `uv run --with nbmake`).

### Build docs

```shell
./ci/build_docs.sh
```

Runs a full Sphinx build (`sphinx-build -E`) and writes HTML output to
`docs/_build/html/`. The `-E` flag forces a clean rebuild of the environment,
so cached autoapi output is always regenerated.

Requires the `docs` dependency group:

```shell
uv sync --group docs
```

### Preview docs

```shell
./ci/preview_docs.sh
```

Serves the built docs locally at <http://localhost:8080>. If no build exists
yet, `build_docs.sh` is run first. To rebuild while the server is running,
open a second terminal and run `./ci/build_docs.sh` — the server picks up the
new output on the next browser refresh.

The port can be overridden with the `PORT` environment variable:

```shell
PORT=9000 ./ci/preview_docs.sh
```

## Internal release readiness

SAGEflex is currently internal research software. Do not push a release tag,
create a public release, upload a distribution, or synchronize an experiment
to an external service unless the project owner gives explicit authorization.

The `Internal release checks` workflow and the equivalent local commands only
test and build the package. They have no publish job, artifact-upload step, or
package-index credentials:

```shell
bash ci/tests.sh
uv build
```

Keep the version in `pyproject.toml` and `docs/conf.py` aligned when preparing a
local candidate. Public release instructions will be added only when the
repository is approved for publication.

`CITATION.cff`, `CHANGELOG.md`, contribution templates, and
{doc}`newcomer-issue-drafts` are local readiness material. Their presence does
not authorize creating an online issue, tag, release, package, or tracking run.

## Updating dependencies

To update a single package without touching anything else:

```shell
uv lock --upgrade-package <package>
```

To upgrade all dependencies to their latest allowed versions:

```shell
uv lock --upgrade
```

### Upgrading JAX

JAX releases frequently and Flax must be updated in lockstep — Flax pins tightly
to specific JAX versions and will silently misbehave or error if the versions are
mismatched.

`pyproject.toml` pins JAX with a minor-version constraint (e.g. `jax==0.9.*`).
When moving to a new minor version:

1. Update the JAX constraint in `pyproject.toml` (e.g. `jax==0.10.*`).
2. Check the [Flax changelog](https://github.com/google/flax/blob/main/CHANGELOG.md)
   for the minimum Flax version that supports the new JAX release, and add an
   explicit lower-bound pin for Flax (e.g. `flax>=0.10.2`).
3. Regenerate the lockfile:

   ```shell
   uv lock
   ```

4. Run the full test suite and smoke training run to catch any API changes:

   ```shell
   bash ci/tests.sh
   uv run sageflex train conf/ippo_hems_smoke.py
   ```

```{toctree}
:maxdepth: 1
:hidden:

custom-environment
custom-algorithm
newcomer-issue-drafts
```
