"""Public package imports must remain dependency-light and side-effect free."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap


def test_public_import_has_no_discovery_or_heavy_dependencies(tmp_path):
    script = textwrap.dedent(
        """
        import contextlib
        import importlib
        import io
        import json
        import sys
        import warnings
        from pathlib import Path

        def reject_discovery(*args, **kwargs):
            raise AssertionError("import sageflex must not discover modules")

        Path.glob = reject_discovery
        importlib.import_module = reject_discovery
        warnings.simplefilter("error")
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            import sageflex

        forbidden = ("jax", "grain", "pandas", "scipy", "matplotlib")
        loaded = sorted(
            root
            for root in forbidden
            if any(
                module_name == root or module_name.startswith(root + ".")
                for module_name in sys.modules
            )
        )
        print(json.dumps({
            "loaded": loaded,
            "stderr": stderr.getvalue(),
            "stdout": stdout.getvalue(),
            "exports": sorted(sageflex.__all__),
        }))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        text=True,
    )

    report = json.loads(result.stdout)
    assert report == {
        "exports": [
            "animate_run",
            "build_environment",
            "build_episode_provider",
            "build_experiment",
            "download_dataset",
            "evaluate",
            "init_data",
            "init_project",
            "load_config",
            "plot_dispatch",
            "plot_dispatches",
            "plot_network",
            "plot_run_costs",
            "sweep",
            "train",
            "verify_data",
        ],
        "loaded": [],
        "stderr": "",
        "stdout": "",
    }
    assert result.stderr == ""


def test_public_environment_imports_do_not_load_power_flow_or_enable_x64():
    script = textwrap.dedent(
        """
        import json
        import sys
        import jax

        before = bool(jax.config.read("jax_enable_x64"))
        from sageflex.envs import (
            ConstraintNumericBounds,
            DeviceNumericBounds,
            DistNetEnv,
            HEMS,
            NetworkNumericBounds,
            TransDistNetEnv,
        )
        from sageflex.devices.battery import BlockBattery

        solver_prefixes = (
            "sageflex.networks.Network_3ph_pf_jax",
            "sageflex.networks.transmission_nr_sparse",
            "sageflex.networks.distribution_core",
            "sageflex.networks.transmission",
        )
        print(json.dumps({
            "before": before,
            "after": bool(jax.config.read("jax_enable_x64")),
            "bounds_module": DeviceNumericBounds.__module__,
            "constraint_bounds_module": ConstraintNumericBounds.__module__,
            "network_bounds_module": NetworkNumericBounds.__module__,
            "solver_modules": sorted(
                name for name in sys.modules if name.startswith(solver_prefixes)
            ),
        }))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(result.stdout) == {
        "before": False,
        "after": False,
        "bounds_module": "sageflex.devices.types",
        "constraint_bounds_module": "sageflex.devices.types",
        "network_bounds_module": "sageflex.networks.api",
        "solver_modules": [],
    }


def test_explicit_environment_class_is_constructed():

    from types import SimpleNamespace
    from sageflex import build_environment

    class _ProjectEnvironment:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    provider = SimpleNamespace(interval_seconds=900, episode_length=4)

    def _config(**overrides):
        fields = dict(
            environment=_ProjectEnvironment,
            environment_options={},
            hours=1.0,
            dt=0.25,
            episode_length=4,
            network_name="hems",
            action_type="continuous",
            discrete_action_bins=5,
            agent_configs=[],
        )
        fields.update(overrides)
        return SimpleNamespace(**fields)

    env = build_environment(
        _config(agent_configs=[{"agent_name": "home_0"}]),
        data_split="test",
        episode_provider=provider,
    )

    assert type(env) is _ProjectEnvironment
    assert env.kwargs["episode_provider"] is provider
    assert env.kwargs == {
        "discrete_action_bins": 5,
        "action_type": "continuous",
        "agent_configs": [{"agent_name": "home_0"}],
        "dt": 0.25,
        "episode_provider": provider,
        "hours": 1,
        "data_split": "test",
        "network_name": "hems",
    }
