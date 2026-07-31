# API stability

SAGEflex is pre-1.0 research software. “Public” therefore means documented and
supported, not permanently frozen. This page records which interfaces users may
build on today and prevents internal JAX implementation details from becoming
accidental APIs.

## Stability levels

Public
: Documented user-facing behaviour. Changes are announced in release notes and,
  when practical, retain a deprecation period or a migration guide. Scientific
  correctness fixes may land immediately, but must explain any result change.

Provisional
: Documented research interfaces that are useful for extension but still being
  shaped by active experiments. They may change without a compatibility shim;
  material changes are called out in release notes and tutorials.

Internal
: Implementation details with no compatibility promise. Private names, trainer
  buffers, compiled helper functions, cache layout internals, and solver state
  may change at any time.

## Current public interfaces

The following are the supported entry points in the current source tree:

- The `sageflex train CONFIG` and `sageflex evaluate CONFIG --model PATH`
  commands. The old `src/train.py` and `src/test.py` paths are temporary thin
  wrappers for one release, not separate public workflows.
- Top-level `sageflex.train(config)` and `sageflex.evaluate(config, ...)` for
  already-loaded configs. Their side effects match the corresponding commands;
  their return values are provisional.
- Python experiment configuration loaded by top-level `sageflex.load_config`,
  including `agent_configs`,
  `profile_data`, split proportions, and `data_storage`.
- Strict environment construction through top-level
  `sageflex.make_env(config, mode="train" | "test")` after a
  purpose-restricted provider has been assigned to `config.episode_provider`,
  plus the documented `reset`, `step`, and opt-in `step_with_telemetry`
  contracts. `reset` and `step` return `(EnvState, TimeStep)`; the core never
  auto-resets.
- The compact profile-data manifest version documented in the
  [Dataset Authoring Guide](tutorials/06_dataset_authoring.md). Dataset arrays
  are `float32`; provider leaves have shape `(B, P_group, T)`.

The environment contract changed deliberately during the pre-1.0 Phase 2
migration. The old `(observations, state)` reset result and five-value
`step_env` result have been removed without aliases. Migrate direct loops as
follows:

```python
state, time_step = env.reset(key, episode_step)
next_state, next_time_step = env.step(
    step_key,
    state,
    actions,
    next_episode_step,
)
```

`TimeStep` stores per-agent `observations` and `rewards`, one non-repeated
`global_observation`, typed `costs` and `constraints`, scalar `first`,
`terminated`, and `truncated` flags, and a scalar float32 `discount`.
Task-defined termination and finite-data truncation are separate; either makes
`discount == 0`. A reset timestep has `first=True`, zero reward/cost/constraint
values, and `discount == 1`. Concrete `EnvState` fields remain provisional;
algorithms should treat state as an opaque fixed-shape PyTree.

`env.action_spec()` describes the exact public action leaves. Standard
continuous actions are flat `float32` arrays in `[-1, 1]`; standard discrete
actions are flat `int32` categorical indices in `[0, action_nbins)`. Device
configs cannot silently override the environment-wide action distribution.

These interfaces remain pre-1.0. `make_env` intentionally does not create or
own a provider; the ergonomic context-managed experiment lifecycle remains a
future roadmap phase.

## Current provisional interfaces

- `EnvLogic`, `DeviceSpec`, device catalogues, layout helpers, and
  custom reward, observation, constraint, or step hooks.
- `GrainEpisodeProvider`, `build_episode_provider`, split selection,
  normalization statistics, and provider memory accounting.
- `TimeStep.costs`, signed raw/normalised constraint margins, non-negative
  violations, and their applicability masks under `TimeStep.constraints`.
- Trainer classes and algorithm configuration dataclasses.
- The return values of top-level `sageflex.train` and `sageflex.evaluate`.
- Direct environment-only lifecycle management around `make_env`.
- Telemetry dictionaries, evaluation helpers, and visualization payloads.
- Network-model adapters and solver diagnostics.

These surfaces are intended for research extension, but their exact signatures
may change while the architecture roadmap is implemented.

Provider access is purpose-restricted: training can read train/validation,
evaluation can read train/test, and normalization statistics are fitted and
read from train only. Checkpoint selection accepts validation records only.

## Internal interfaces

- Rollout and optimization buffers, scan carry structures, and vmapped helper
  functions inside trainers.
- Environment state fields and intermediate device/network contribution arrays.
- Profile preprocessing, memory-map, fingerprint, and persistent-cache
  implementation details.
- Private compilation helpers and solver internals.
- Any name beginning with `_`, unless a document explicitly says otherwise.

Depending on an internal shape or dictionary key in an experiment is possible,
but it makes that experiment responsible for its own migration.

## Promoting an interface

Promoting a provisional interface to public requires user documentation, typed
inputs and outputs, explicit array shapes and dtypes, focused tests, and one
real example. A decision that changes architectural boundaries should also use
the [ADR template](architecture/adr/template.md).
