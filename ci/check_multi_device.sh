#!/usr/bin/env bash
set -euo pipefail

# Run in a fresh process: JAX reads the device count at initialization.
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  uv run --no-sync pytest -q \
  tests/unit/algorithms/test_parallel_envs.py \
  tests/unit/experiments/test_training_resume.py::test_saved_checkpoint_can_change_environment_device_count
