# Changelog

All notable changes to SAGEflex will be documented here. Entries remain under
`Unreleased` until a maintainer cuts a versioned release.

## Unreleased

### Added

- Typed environment, device, network-backend, learner, policy, and scenario
  contracts for JAX-native research experiments.
- Versioned local run bundles with exact resume, validation-only selection,
  evaluation, provenance, local sweeps, and optional offline tracking.
- Strict manifest-backed compact profile data with persistent local caches and
  one Grain loading path.
- Certified differentiability contracts for the supported HEMS fixture.

### Changed

- Consolidated experiment construction and environment transitions into
  explicit host-build and compiled-kernel boundaries.
- Replaced legacy training, data, and compatibility paths with one documented
  public API and CLI.

### Security

- Kept release creation, package upload, and external experiment synchronization
  as explicit maintainer or operator actions rather than side effects of CI.
