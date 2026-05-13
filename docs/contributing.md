# Developer guide

## Project Structure

```
conf/                          Python config files
src/
  train.py                     Training entry point
  test.py                      Evaluation entry point
  sageflex/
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
      env_base.py              Base environment class
      env_blocks.py            Device blocks (battery, heat pump, generator)
      registry.py              Environment registry (@register_env)
      interface.py             Environment interface validation
    utils/
      config_loader.py         Python config file loader
      artifacts.py             Checkpoint save/load helpers
      evaluate_consecutive_days.py  Multi-day evaluation with state carry-over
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
