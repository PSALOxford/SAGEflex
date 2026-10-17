#!/usr/bin/env bash
set -euo pipefail

# Reuse the portability-sensitive tests without recompiling every learner
# and numerical case on each operating system. Linux PRs run the non-benchmark suite.
bash ci/tests.sh \
  tests/unit/test_cli.py \
  tests/unit/test_packaging.py \
  tests/unit/data/test_data_setup.py::test_installed_init_data_discovers_checkout_from_working_directory \
  tests/unit/data/test_data_setup.py::test_init_verify_and_stale_certificate_boundary \
  tests/unit/experiments/test_run_artifacts.py \
  tests/unit/experiments/test_training_runner.py::test_training_output_supports_redirected_windows_console
