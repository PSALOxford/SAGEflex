# Changelog

The first planned release is 1.0.0. Changes remain under `Unreleased`
until a maintainer creates the release.

## Unreleased

### Added

- Editable Python training configurations, standalone tutorials and
  `sageflex init` projects with project-local results.
- Optional CLNR household demand profiles with `sageflex download clnr-data`.
- Downloadable examples for power flow, sensitivities, network diagrams
  and dispatch animations.
- Typed environment, device, network-backend, learner, policy, and scenario
  contracts for JAX-native research experiments.
- Versioned local run bundles with exact resume, validation-only selection,
  evaluation, provenance, local sweeps, and optional offline tracking.
- Strict manifest-backed compact profile data with persistent local caches and
  one Grain loading path.
- Certified differentiability contracts for the supported HEMS fixture.

### Changed

- The standard installation includes pandapower and PYPOWER. Remove
  `--extra power-flow` from existing installation commands.
- Evaluation checks the selected implementations and warns when only
  the package fingerprint differs. Use `sageflex evaluate RUN_DIR --strict-source`
  for an exact source check. Checkpoint resume always requires it.
- The default episode provider checks the profile interval against `dt`
  and verifies cached arrays without parsing the original profiles again.
- QMIX accepts both increasing and decreasing exploration schedules.
- Consolidated experiment construction and environment transitions into
  explicit host-build and compiled-kernel boundaries.
- Replaced legacy training, data, and compatibility paths with one documented
  public API and CLI.
- Made policy selection explicit: validation-selected runs evaluate update zero
  and later boundaries over declared seeds, while final-checkpoint runs cannot
  silently reserve or ignore validation data.
- Replaced shuffled time-series split membership with chronological train,
  validation, and test ranges; explicit persisted splits must preserve the same
  temporal boundaries.
- Made constrained-RL intent explicit. Soft RL records shaped return and selects
  maximum validation return; hard RL records normalized violation and uses
  feasibility-first economic-cost selection with an explicit tolerance.
- Required formal IPPO runs to consume complete chronological episodes per
  update and made invalid or misspelled constraint weights fail fast.
- Kept validation tracking aggregate-only while adding a compact PPO training
  diagnostic set: actor/critic loss, entropy, approximate KL, clip fraction,
  and continuous-policy standard deviation.

### Security

- Kept release creation, package upload, and external experiment synchronization
  as explicit maintainer or operator actions rather than side effects of CI.
