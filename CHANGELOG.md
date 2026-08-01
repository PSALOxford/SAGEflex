# Changelog

All notable changes to SAGEflex will be documented here. The project has not
published a versioned release; entries remain under `Unreleased` until the
project owner explicitly authorizes publication.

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

- Removed package-publishing workflows and artifact uploads while SAGEflex is
  internal research software.
