# Developer guide

## Project structure

| Location | Responsibility |
| --- | --- |
| `conf/` | Maintained executable experiment configs. |
| `src/sageflex/envs/` | GridEnv and the three standalone grid environments. |
| `src/sageflex/devices/` | Battery, heat-pump, generator, demand and solar models with their profile schemas. |
| `src/sageflex/agents/` | Device ownership, policy networks and exact-size neural batches. |
| `src/sageflex/env_tools/` | Construction, exact-size batching, and explicit diagnostics. |
| `src/sageflex/networks/` | Network blocks and power-flow solvers. |
| `src/sageflex/algorithms/` | Standalone algorithms, each with its own learning loop. |
| `src/sageflex/algorithm_tools/` | Small mathematical operations, config loading, sweeps, recording and checkpoint I/O. |
| `src/sageflex/data/` | Profile schemas, strict manifests, verified sources, Grain providers, and scenarios. |
| `src/sageflex/evaluation/` | Policy evaluation, validation, selected-run loading and chronological replay. |
| `src/sageflex/viz_tools/` | Standard rollout, learning, dispatch, and grid visualizations. |
| `docs/`, `ci/`, `tests/` | Public contracts and tutorials, reproducible automation, and focused executable evidence. |
| `runs/`, `sweeps/` | Generated authoritative experiment artifacts; never implementation source. |

`src/sageflex/api.py` and the CLI provide the main public entry points. Use the
extension table below to find the files for your change. The detailed ownership
map is in `.agent/architecture.toml`.

## First source reading

After the quickstart, follow one IPPO update in this order. Paths below are
relative to `src/sageflex/` unless stated otherwise.

| Question | Read |
| --- | --- |
| What does the experiment select? | `conf/hems/ippo_smoke_2node.py` at the repository root |
| Who loads the Python config and constructs its dataclass? | `algorithm_tools/configuration.py`: `load_config`, `_build_config` |
| How are the data, environment, and learner built? | `api.py`: `build_experiment` |
| Who calls the learner? | `algorithms/ippo.py`: `learn`, `_update_chunk` |
| What happens in one learning update? | `algorithms/ippo.py`: `IPPOLearner._update` |
| How does the policy interact with the environment? | `IPPOLearner._collect_trajectories`, then `envs/grid_env.py`: `step` |
| In what order does physics run? | `envs/grid_env.py`: `step_env` |
| What does a battery action do? | `devices/battery.py`: `BlockBattery.decode_action`, `step_from_requested_power` |
| Where are costs, constraints, and rewards defined? | `envs/grid_env.py`: `costs`, `constraints`, `rewards` |
| What objective updates the policy? | `algorithms/ippo.py`: `_compute_advantages`, `_loss`, `_update_epochs` |

`_compute_advantages` uses `gae` in `algorithm_tools/advantages.py` for the
advantage recurrence. Read {doc}`concepts/jax-execution` for `vmap`, `scan`,
and PyTrees. State records use `.replace(...)` to return a changed copy,
not to mutate the previous state. Each algorithm declares its rollout record.
PPO rollout tensors use `(time, agents, environments, ...)`; its learning
batches use `(agents, samples, ...)` and exclude rollout telemetry.

`IPPOLearner.update` calls the compiled `_update`. Read `_update` for the
equations and their order. Its local `learn` function controls the update loop.
Shared operations in `algorithm_tools/training.py` record checkpoints,
validation and logs; skip artifact handling on the first pass.

`networks/` contains both network blocks and numerical solvers. Blocks connect
agent meters to buses; solvers compute voltages and flows. All production module
paths have at most three components, such as `sageflex.networks.distribution`.

Batching does not imply parameter sharing. For three agents A, B, and C with
matching observation/action shapes and network structure, one execution group
can evaluate all three. Independent parameters use indices `[0, 1, 2]`;
sharing only A and B uses `[0, 0, 1]`. These are `parameter_set_indices` in
`agents/batching.py`. The config's `agent_parameter_groups`
selects sharing; shape compatibility selects execution groups.
`_apply_policy` in `algorithms/ippo.py` uses those indices to select weights.
Keep three batches distinct: parallel environments are simulation copies;
agent execution groups batch neural-network calls; device groups batch
physical updates.

## Experiment lifecycle invariants

Keep algorithm equations separate from the code that runs experiments:

- a learner owns JAX state, one compiled update, policy export, and exact state
  serialization/restoration;
- the algorithm's `learn` owns the host loop; shared operations handle
  recording, checkpoints, validation, tracking and explicit resume;
- evaluation loads an inference-only policy from a validated run directory and
  never rebuilds trainer internals;
- test data is unavailable to training/model selection;
- local run and sweep files remain the experiment record, even when W&B
  stores a copy.

When changing checkpoints, compare an explicit resume from a saved checkpoint
with uninterrupted execution. The runner does not promise recovery from arbitrary
interruptions. New artifact fields need a schema/version decision.

Let Python and JAX report invalid inputs. Do not duplicate shape, type, unit,
or time-boundary checks throughout execution. Document the requirements instead.
Keep physical equations, solver status, and explicit diagnostic tools. See
[ADR 021](architecture/adr/021-direct-research-execution.md).

Use `updates_per_chunk` for normal reporting. Do not add per-environment-step or
per-update `device_get` calls to the production path; per-update synchronization
belongs only behind `log_each_update=True`.

## Where each extension belongs

The table is a change-scope contract: a normal extension should touch the
listed files and focused tests, not unrelated runner or environment layers.

| Change | Expected implementation files | Evidence and documentation |
| --- | --- | --- |
| Experiment parameters only | one file under `conf/` | training/evaluation command and recorded run identity |
| Manifest-backed dataset | dataset `manifest.json` and group CSVs; no Python when an existing schema fits | dataset-authoring guide and data schema tests |
| Built-in device type | Its physical model and `DEVICE_SPEC` in `devices/`, and only the relevant standard environment method | device equation, layout, JIT, accounting, and tutorial tests |
| Grid state, action, observation, cost, constraint, reward, or transition | `envs/grid_env.py` or one focused `GridEnv` subclass | focused environment-method test and customization guide |
| Network block | one implementation under `networks/`; construction helpers, if needed, stay under `env_tools/` | network contract, trusted numerical case, config, and tutorial |
| Algorithm | one readable module exporting an `AlgorithmDefinition`; the experiment imports that object directly | learner/policy, checkpoint, resume, evaluation, guide, and executable tutorial |
| Public artifact field | `algorithm_tools/artifacts.py`, its format version, and the producing/reading boundary | round-trip, tamper, migration decision, and artifact docs |

Start with {doc}`custom-environment` or {doc}`custom-algorithm`; both show the
exact contract before framework-level changes are needed.

## Documentation and comments

Use simplified technical English for documentation, docstrings, and comments.
Follow the principles of [ASD-STE100](https://www.asd-ste100.org/STE_faq.html).
This project does not claim full compliance with its controlled dictionary.

- Use short sentences with an explicit subject and verb.
- Give one main instruction per step. Put steps in execution order.
- Use active voice when the actor is known. Name the component that acts.
- Use one term for one concept. Do not alternate between synonyms for variety.
- Keep necessary articles and connecting words. Short text must still be clear.
- State conditions before instructions. Keep warnings next to the relevant step.
- Preserve equations, units, signs, shapes, API names, and parameter names.
- Keep standard research terms, such as PyTree, rollout, adjoint, and covariance.
- Explain why code is needed or what an equation means. Do not repeat the syntax.
- Explain each concept where it is first needed; link to it instead of repeating
  the explanation across tutorials.
- Distinguish commands the reader must run from cells that use temporary files
  or bundled examples. State which paths and values the reader must replace.
- Remove introductions and summaries that only repeat the headings. Keep the
  assumptions and limitations needed to interpret the example.

Keep these concepts separate:

| Term | Use |
| --- | --- |
| Episode | A sequence of environment transitions with an episode boundary. |
| Rollout | Transitions collected by a learner or evaluator; not necessarily a complete episode. |
| Learner update | One call to the learner's update operation; it can contain several optimizer steps. |
| Checkpoint | Saved learner and runner state used to resume training. |
| Policy artifact | Saved inference policy; not a training checkpoint. |
| Constraint violation | A measured excess over a constraint limit; not a safety guarantee. |

For a text-only change, preserve command blocks and parameter values. Check
the documentation build and links. If code comments or docstrings change,
check that the executable code remains unchanged. Keep notebook figures and
outputs unless the example itself changes.

## Setup

Install the package with all development dependencies:

```shell
uv sync --group dev --group docs --group typing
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
bash ci/tests.sh
```

Runs the unit suite with `pytest -q --ignore=tests/unit/benchmarks`. Tests are
discovered from `tests/unit/`; benchmark-specific tests are excluded from CI
and local preflight. To check one affected area, pass pytest arguments:

```shell
bash ci/tests.sh tests/unit/test_cli.py
```

### Local preflight and CI scope

For a runtime, CLI, data, or artifact fix, run its focused tests and:

```shell
bash ci/check_pr_build.sh
```

This prepares verified data, runs the portability-sensitive tests listed in
`ci/check_platform.sh`, then executes installed IPPO and primal-dual IPPO CPU
smoke training. It is **not** the full numerical suite. Broad scientific,
architecture, and dependency changes require:

```shell
bash ci/check_pr_build.sh --full
```

The full mode replaces the portability subset with all non-benchmark unit tests;
data setup and both smoke runs are unchanged. Documentation-only edits need the strict
documentation build and any changed executable examples, not learner tests.
For workflow edits, run actionlint and check the affected commands and triggers.

GitHub Actions uses this schedule:

| Trigger | Checks |
| --- | --- |
| Code/config/test PR | Linux portability subset, typing, and two installed training smokes. |
| Relevant push to `main` | Linux portability subset, typing, and two installed training smokes. |
| Manual `tests` workflow | Non-benchmark unit suite and installed smokes on Linux, macOS, and Windows; typing. |
| Relevant documentation changes | Separate `docs` workflow: CPU quickstart, strict Sphinx build, and internal links. |
| Relevant tutorial changes | Separate `notebooks` workflow: execute tutorials with a reduced CPU budget and check curated outputs. |

Package source, experiment configs, and dependencies also trigger the docs and
notebook workflows because they can break executable examples. Prose and brand
asset edits do not run the numerical suite. Exact path filters live in
`.github/workflows/`; newer runs cancel superseded runs of the same PR.
Long training and GPU benchmarks are not automatic CI jobs.
Benchmark-only changes do not trigger the `tests` workflow.

Before a release or dependency upgrade, select the candidate branch under
**Actions → tests → Run workflow** for the full three-platform check. A manual
dispatch also runs the full non-benchmark unit suite. Run it when a change
needs remote numerical or cross-platform validation; ordinary PRs do not run
that suite. This does not replace the local full preflight required for broad
scientific or architecture changes. A manual dispatch does not publish
anything. If branch protection is enabled later,
account for path-filtered workflows: an untriggered workflow cannot supply a
required check.

Optional manual checks and longer benchmark experiments are documented in the
repository's
[`tests/manual/README.md`](https://github.com/PSALOxford/SAGEflex/blob/main/tests/manual/README.md).
These scripts are not part of the default CI test suite.

### Static type checking

```shell
uv run --no-sync basedpyright
```

The checked files are listed under `[tool.basedpyright]` in `pyproject.toml`.
The checked boundary covers the currently clean host-side contracts and
runtime-support modules listed in that configuration. It grows by adding a
module only when that module passes the configured basic-mode policy without a
generated baseline or source-code ignores. JAX-, Flax-, Pandas-, and
Matplotlib-heavy modules remain an explicit typing migration rather than being
listed as checked. Static analysis complements runtime validation: it does not
replace checks on user configuration, serialized data, researcher-authored
components, array shapes and dtypes, or numerical domains. In particular, an
``isinstance`` that looks redundant from an annotation may still protect a
public Python constructor from callers that do not run a type checker.

### Notebook tests

```shell
./ci/run_notebooks.sh
```

Executes every tutorial notebook under `docs/tutorials/` using
[nbmake](https://github.com/treebeardtech/nbmake) and fails if any cell raises
an error. Expensive GPU tutorials use an explicit reduced CPU budget in CI;
that mode checks the public lifecycle, not scientific performance. The script
also verifies that curated source-controlled outputs have not been stripped.
Timeout is 30 minutes per notebook. Requires the `nbmake` package (installed
automatically via `uv run --with nbmake`).

To refresh published output after deliberately executing the full notebooks,
write the executed copies to a separate directory and run:

```shell
uv run python ci/check_notebook_outputs.py --update-from PATH
```

Only declared cells are retained. The updater removes ANSI escapes, local
paths, compiler warnings, and long training logs; CI rejects uncurated output
or notebooks that lose their expected figures.

### Build docs

```shell
./ci/build_docs.sh
```

Runs a clean Sphinx build with warnings treated as errors and writes HTML to
`docs/_build/html/`. Public API pages use explicit autodoc targets; internal
module trees are not published as reference.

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

## Release readiness

The `Release checks` workflow and the local commands below validate a
candidate without publishing it. They have no package-index credentials,
release creation step, or artifact upload:

```shell
bash ci/check_pr_build.sh --full
uv build
```

Also manually dispatch `tests` on the candidate branch for all three operating
systems; the manual `Release checks` workflow verifies Linux packaging only.

Keep the version in `pyproject.toml` and `docs/conf.py` aligned when preparing a
candidate. Creating a tag, release, or package upload is a separate explicit
maintainer action, so running verification cannot publish by accident.
The complete candidate and publication checklist is in {doc}`releasing`.

`CITATION.cff`, `CHANGELOG.md`, contribution templates, and
{doc}`newcomer-issue-drafts` provide the source material for a release and its
follow-up contributor work.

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

JAX releases frequently, so JAX and Flax compatibility must be verified
together. Incompatible releases may fail during import, tracing, or compiled
execution.

`pyproject.toml` pins JAX with a minor-version constraint (currently
`jax==0.11.*`).
When moving to a new minor version:

1. Update the base, CUDA, and TPU JAX constraints in `pyproject.toml` to the
   same minor release family.
2. Check the [Flax changelog](https://github.com/google/flax/blob/main/CHANGELOG.md)
   for a release that supports the new JAX version, then constrain Flax to that
   compatible minor family. SAGEflex currently uses `flax>=0.12.8,<0.13` with
   JAX 0.11.
3. Regenerate the lockfile:

   ```shell
   uv lock
   ```

4. Run the full local preflight, then manually dispatch the `tests` workflow
   on the candidate branch to catch platform-specific dependency changes:

   ```shell
   bash ci/check_pr_build.sh --full
   ```

```{toctree}
:hidden:

newcomer-issue-drafts
```
