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

- Python experiment configuration loaded by
  `sageflex.utils.config_loader.load_config`, including `agent_configs`,
  `profile_data`, split proportions, and `data_storage`.
- Environment construction through `sageflex.envs.make_training_env` and the
  documented `reset`, `step_env`, and `step_with_telemetry` contracts.
- The compact profile-data manifest version documented in the
  [Dataset Authoring Guide](tutorials/06_dataset_authoring.md). Dataset arrays
  are `float32`; provider leaves have shape `(B, P_group, T)`.
- The current research runners, `src/train.py` and `src/test.py`, including their
  documented command-line arguments and saved outputs.

These interfaces remain pre-1.0. The planned `sageflex train` and
`sageflex evaluate` commands do not exist yet and are not presented here as
current APIs.

## Current provisional interfaces

- `EnvironmentDefinition`, `DeviceSpec`, device catalogues, layout helpers, and
  custom reward, observation, constraint, or step hooks.
- `GrainEpisodeProvider`, `build_episode_provider`, split selection,
  normalization statistics, and provider memory accounting.
- Signed raw/normalised constraint margins and their applicability masks under
  `infos["margins"]`.
- Trainer classes and algorithm configuration dataclasses.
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
