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
            "build_environment",
            "build_experiment",
            "evaluate",
            "load_config",
            "plot_dispatch",
            "plot_dispatches",
            "sweep",
            "train",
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
        from sageflex.envs.env_blocks import BlockBattery

        solver_prefixes = (
            "sageflex.networks.Network_3ph_pf_jax",
            "sageflex.networks.transmission_nr_sparse",
            "sageflex.envs.networks.distribution_core",
            "sageflex.envs.networks.transmission_core",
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
        "bounds_module": "sageflex.envs.env_blocks",
        "constraint_bounds_module": "sageflex.envs.env_blocks",
        "network_bounds_module": "sageflex.envs.networks.api",
        "solver_modules": [],
    }
