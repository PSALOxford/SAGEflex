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
        "exports": ["evaluate", "load_config", "make_env", "train"],
        "loaded": [],
        "stderr": "",
        "stdout": "",
    }
    assert result.stderr == ""
