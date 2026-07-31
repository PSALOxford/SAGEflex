# Developer guide

## Project Structure

```
conf/                          Python config files
src/
  train.py                     Temporary training compatibility wrapper
  test.py                      Temporary evaluation compatibility wrapper
  sageflex/
    cli.py                     Installable `sageflex` command parser
    api.py                     Dependency-light public Python functions
    experiments/
      training.py              Shared training implementation
      evaluation.py            Shared evaluation implementation
    algorithms/
      ippo.py                  Independent PPO trainer
      primal_dual_marl.py      Primal-Dual MARL trainer
      config.py                BaseTrainingConfig and shared fields
      util.py                  Shared JAX utilities (GAE, Gaussian helpers, etc.)
    data/
      contracts/               Contracts specifying required signals for HEMS dataset
      dependencies/
        block_contracts.py     Registry, Env and JSON block contract parsing
        resolver.py            Block contract dependency resolver
        types.py               Dataclasses for block contracts
      envs/
      networks/
      validation/
        docs/                  Additional documentation on data validation
        schemas/               JSON schemas for manifest and contract validation
        toy_data_[...]/        Example datasets - passing and failing
        default-manifest-v0.1.json  Manifest fallback
        preprocessor.py        Preprocessing pipeline implementation
        README.md              Data validation documentation and usage instructions
        validator.py           Validation entry point
      CHECKLIST.md             Data validation checklist for new datasets
      providers.py             Episode batch providers
    envs/
      distnet_env.py           Distribution network environment (IEEE-13, etc.)
      hems.py                  HEMS grouped-household environment
      env_base.py              Shared layout and typed-device batch execution
      device_catalog.py        Explicit device protocol and constraint metadata
      env_blocks.py            Passive and controllable physical blocks
      registry.py              Explicit built-in environment mapping and factory
      interface.py             Environment interface validation
    utils/
      config_loader.py         Python config file loader
      artifacts.py             Checkpoint save/load helpers
      evaluate_stateful_episodes.py Multi-day evaluation with state carry-over
    viz/
      rollout_viz_tools.py     Rollout plotting
      training_curves.py       Training curve plotting
outputs/                       Generated training and evaluation outputs
tests/                         pytest test suite
pyproject.toml                 Project and dependency specification
environment.yml                Conda environment specification
```

## Setup

Install the package with all development dependencies:

```shell
uv sync --group dev --group docs
```

Install the pre-commit hooks (runs automatically on every `git commit`):

```shell
uv run pre-commit install
```

The hooks check for trailing whitespace, missing end-of-file newlines, valid YAML, and accidentally committed large files.

To run the hooks manually across the whole repository without committing:

```shell
uv run pre-commit run --all-files
```

## CI scripts

All scripts live in `ci/` and can be run from any working directory.

### Tests

```shell
./ci/tests.sh
```

Runs the unit test suite with `pytest -vv`. Tests are discovered from `tests/unit/`.

Optional manual checks and longer benchmark experiments are documented in
[`tests/manual/README.md`](../tests/manual/README.md). These scripts are not
part of the default CI test suite.

### Notebook tests

```shell
./ci/run_notebooks.sh
```

Executes every tutorial notebook under `docs/tutorials/` using
[nbmake](https://github.com/treebeardtech/nbmake) and fails if any cell raises
an error. Timeout is 10 minutes per notebook. Requires the `nbmake` package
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

## Preparing a release

1. Update the version in `pyproject.toml` and `docs/conf.py` to the new version
   string (e.g. `0.2.0`).

2. Commit the version bump:

   ```shell
   git commit -m "Bump version to 0.2.0"
   ```

3. Tag the commit and push both the commit and the tag:

   ```shell
   git tag v0.2.0
   git push origin main --tags
   ```

   Pushing a `v*` tag triggers the **Publish to TestPyPI** workflow automatically.
   Check the Actions tab to confirm it completes successfully and that the package
   installs cleanly from TestPyPI before proceeding.

4. Create a GitHub release from the tag:

   ```shell
   gh release create v0.2.0 --title "v0.2.0" --generate-notes
   ```

   `--generate-notes` populates the release body with an auto-generated changelog
   based on merged pull requests since the previous release. Edit the release on
   GitHub afterwards if you want to add a summary or highlight breaking changes.

5. When ready to publish to PyPI, manually dispatch the **Publish to PyPI** workflow.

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
```
