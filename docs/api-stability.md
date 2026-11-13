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
: Implementation details with no compatibility promise. Private names, learner
  buffers, compiled helper functions, cache layout internals, and solver state
  may change at any time.

## Current public interfaces

The following are the supported entry points in the current source tree:

- The `sageflex train CONFIG [--resume RUN_DIR]` and
  `sageflex evaluate RUN_DIR [--data-path DATASET]` commands, plus
  `sageflex plot-dispatch RUN_DIR [--seed SEED] [--episode INDEX]`. Training
  publishes one versioned run bundle; evaluation resolves its selected
  inference policy from `selection.json`; dispatch replays one episode already
  bound by the latest independent evaluation. `--data-path` changes only the
  machine-local dataset locator and still verifies the recorded portable
  content identity. The old script wrappers have been removed; there is one
  command path.
- `sageflex init-data [--config CONFIG]` creates a reusable profile-data
  package from schemas declared by the configured `AgentSpec`, `DeviceSpec`,
  and network requirements. With a config, its top-level `data_path` is a
  subpath below repository `data/` and fixes the output location.
  `sageflex verify-data DIRECTORY [--config CONFIG]`
  accepts only packages containing the `data-plan.json` written by init-data
  and writes a content-bound certificate. Bundled source directories are never
  runtime defaults. Experiment construction rejects missing, stale, or
  definition-incompatible certificates before JAX compilation.
- Top-level `sageflex.train(config, ...)` and
  `sageflex.evaluate(run_directory, ...)`, plus `sageflex.plot_dispatch(run_directory, ...)`.
  Their side effects match the corresponding commands; their rich result
  dataclasses remain provisional.
- `sageflex sweep SPEC [--output SWEEP_DIR]` and top-level
  `sageflex.sweep(...)` for validation-selected local sweeps. Optional W&B
  logging supports disabled, offline and online modes; W&B owns uploads.
- Python experiment configuration loaded by top-level `sageflex.load_config`,
  including `agent_configs`, IPPO/MAPPO/QMIX's explicit
  `agent_parameter_groups`, MAPPO's `critic_input_mode`, QMIX's replay,
  target-network, epsilon, and local joint-action limit fields, `data_path`,
  `profile_assignments`, top-level `hours` and `dt` (with resolved
  `episode_length = hours / dt`), and `num_parallel_envs`, the number of
  vectorized environment instances executed simultaneously during training,
  explicit module-level `environment` class selection for both built-in
  and project-local environments,
  split proportions,
  `data_storage`, and the explicit
  `selection_strategy`. Validation selection requires declared validation
  seeds; final-checkpoint selection is a separate intentional mode. Split
  proportions always produce chronological train/validation/test membership;
  neither a seed nor a persisted artifact may reshuffle those boundaries.
  The pre-1.0 field formerly named `episodes_per_batch` is now
  `num_parallel_envs`; current configs accept only the latter so that the
  vectorized execution meaning is explicit.
- Environment construction through top-level
  `sageflex.build_environment(config, data_split="train" | "test",
  episode_provider=provider)` and context-managed
  `sageflex.build_experiment(config, purpose="training" | "evaluation")`, plus
  the documented `reset`, `step`, and opt-in `step_with_telemetry` contracts.
  The builder resolves a purpose-restricted provider, environment, metadata,
  and (for training) learner without mutating config, and closes its provider
  on context exit. Built-in and project-local environments are both selected
  by an explicit module-level `GridEnv` class reference. Its inherited
  class declarations are resolved before provider construction. There is no
  name registry, decorator registration, or subclass discovery.
  Config `data_path` values resolve below repository `data/`;
  the evaluator's `data_path=` argument is an explicit non-identity relocation
  override. `reset` and `step`
  return `(EnvState, TimeStep)`; the core never auto-resets. `reset_from_state`
  accepts an explicit physical initial state. Leaves follow
  `physical_state_fields` order, with shape `(D,)` inside the device domain.
  They are converted to float32. The caller owns input validity.
- Run bundle, resume-checkpoint, inference-policy, and metric schema version
  `1.0.0`. Bundle opening and model loading validate identity fingerprints and
  payload hashes. A policy export is intentionally not a resumable learner
  checkpoint.
- The compact profile-data manifest version documented in the
  [Dataset Authoring Guide](tutorials/06_dataset_authoring.md). Dataset arrays
  are `float32`; provider leaves have shape `(B, P_group, T)`. Its fixed
  `time_axis.interval_seconds / 3600` must equal the environment `dt` in
  hours. Assignment is declared separately for agent, device, and network
  owners as `shared`, `unique`, or `sample_with_replacement`; the latter maps
  each target to one source ID once for the complete run.
- `GridEnv` as the single environment base with plain execution tools.
  Its public pre-1.0 authoring surface is `State`/
  `build_state`, `define_action_spaces`/`apply_actions`, `get_obs`, `get_global_state`, `costs`,
  `constraints`, `rewards`, `step_env`, and the build-time class method
  `network_profile_requirements`. `HEMS`, `DistNetEnv`, and
  `TransDistNetEnv` are sibling `GridEnv` subclasses that provide their own
  `build_network`, `network_step`, and `constraints`; they inherit no physics from each
  other. See
  [ADR 020](architecture/adr/020-single-environment-base.md).
- The documented extension contracts imported as `AgentSpec`, `DeviceSpec`,
  `ConstraintSpec`, `ConstraintNumericBounds`, `DeviceNumericBounds`,
  `StateTelemetry`, and `ProfileTelemetry` from
  `sageflex.envs`;
  `ProfileSchema`, `ProfileSignal`, `ProfileRequirement`, and
  `ResolvedProfilePlan` from `sageflex.data`; and `NetworkBlock`,
  `NetworkNumericBounds`, `PowerFlowResult`, and `SolverStatus` from
  `sageflex.envs`, plus `validate_meter_injections` from
  `sageflex.networks.api`. Models use exact shapes. Call
  `validate_meter_injections` explicitly when developing a custom network;
  normal execution does not audit every input. Every custom device supplies
  float32 construction bounds through `numeric_bounds()` for meter, local-cost
  and named violation reductions.
  Every network block also declares a finite float32
  `injection_component_abs_limit` covering each meter and aggregate P/Q input,
  plus experiment-specific successful substation P/Q, voltage, current, and
  line-flow component bounds through `numeric_bounds()`.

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

`reset` and `reset_from_state` compose with `jax.jit`. The latter uses explicit
physical state arrays rather than sampling them. Supply compatible shapes and
physically valid values; execution does not repair them or add input audits.

`TimeStep` stores per-agent `observations` and `rewards`, one non-repeated
`global_observation`, typed `costs` and `constraints`, scalar `first`,
`terminated`, and `truncated` flags, and a scalar float32 `discount`.
Task-defined termination and finite-data truncation are separate; either makes
`discount == 0`. A reset timestep has `first=True`, zero reward/cost/constraint
values, and `discount == 1`. Concrete `EnvState` fields remain provisional;
algorithms should treat state as an opaque fixed-shape PyTree.

`env.action_spec()` describes the exact public action leaves. Standard
continuous actions are flat `float32` arrays with nominal bounds `[-1, 1]`.
Raw Gaussian policy commands may exceed those bounds; devices decode/clip
locally, while scientific hooks retain the original commands. See
[device action semantics](custom-environment.md#add-a-device-type).
Standard discrete actions are flat `int32` categorical indices in `[0, discrete_action_bins)`. Device
configs cannot silently override the environment-wide action distribution.
Each controllable device may declare a positive fixed `action_dim`; an agent's
standard flat leaf concatenates its owned device vectors in configured device
order. Device execution receives exact `(N_plan, action_dim)` batches rather
than a padded all-device action buffer. The built-in battery, generator, and
heat pump currently remain one-dimensional. See
[ADR 005](architecture/adr/005-device-action-layout.md).

These interfaces remain pre-1.0. Direct `build_environment` intentionally does not
create or own a provider; prefer the context-managed experiment builder unless
an environment-only test needs explicit lifecycle control.

## Current provisional interfaces

- Environment class methods, class-level `agent_spec` / `device_specs`, and
  layout helpers. Stable specification types do not make a particular device
  catalogue membership stable.
- `GrainEpisodeProvider`, split selection,
  normalization statistics, and provider memory accounting.
- `TimeStep.costs`, signed raw/normalised constraint margins, non-negative
  violations, and their applicability masks under `TimeStep.constraints`.
- `AlgorithmDefinition`, `Learner`, `Policy`, algorithm configuration
  dataclasses, direct `config["algorithm"]` references, and the documented
  exact-shape/rollout/distribution helpers under `sageflex.algorithm_tools`.
- The return values of top-level `sageflex.train` and `sageflex.evaluate`.
- `ExecutionGroup` and the read-only grouping/stacking tools in
  `sageflex.agents.batching`, demonstrated in Tutorial 12. Concrete IPPO policy
  parameter-array layouts inspected there remain implementation details, not
  an algorithm-extension contract.
- `SweepSpec`, its distribution classes, parent sweep record details, and W&B
  tracker implementations. The CLI semantics and local-authority rule
  are public; low-level orchestration callbacks are provisional.
- Direct environment-only lifecycle management around `build_environment`.
- Telemetry dictionaries, evaluation helpers, and visualization payloads.
- Concrete network implementations, network measurement pytrees, and solver
  diagnostics. The small `NetworkBlock`/`PowerFlowResult` boundary itself is
  stable.

These surfaces are intended for research extension, but their exact signatures
may change while the architecture roadmap is implemented.

Provider access is purpose-restricted: training can read train/validation,
evaluation can read train/test, and normalization statistics are fitted and
read from train only. Checkpoint selection accepts validation records only.

## Internal interfaces

- Rollout and optimization buffers, scan carry structures, and vmapped helper
  functions inside learners.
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
