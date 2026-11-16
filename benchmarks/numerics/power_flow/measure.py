"""Timing and numerical evidence for prepared fixed-topology power flows."""

from importlib import metadata
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np


def diagnostic_number(number):
    """Keep non-finite numerical failures explicit in standard JSON."""
    number = float(number)
    return number if np.isfinite(number) else str(number)


def wall_times(solve, *, warmups, repeats, batch_size=1):
    all_converged = True
    for _ in range(warmups):
        for _ in range(batch_size):
            all_converged = bool(solve()) and all_converged
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(batch_size):
            all_converged = bool(solve()) and all_converged
        seconds.append(time.perf_counter() - start)
    return {
        "seconds": seconds, "median_seconds": float(np.median(seconds)),
        "all_converged": all_converged,
    }


def measure_jax(network, solve_one, objective_one, *, batch_size, warmups, repeats):
    """Compile once, synchronize each call and carry independent factor states."""
    scales = jnp.ones((batch_size,), dtype=jnp.float64)

    def initial_states():
        return jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (batch_size,) + leaf.shape),
            network.initial_solver_state(),
        )

    forward = jax.jit(jax.vmap(solve_one))
    start = time.perf_counter()
    forward = forward.lower(scales, initial_states()).compile()
    power_flow = jax.block_until_ready(forward(scales, initial_states()))
    forward_compile = time.perf_counter() - start
    print(
        f"Forward: converged={bool(np.all(power_flow.status.converged))}, "
        f"residual={diagnostic_number(np.max(power_flow.status.residual))}, "
        f"compile+first={forward_compile:.2f}s", flush=True,
    )
    state = power_flow.solver_state
    for _ in range(warmups):
        power_flow = jax.block_until_ready(forward(scales, state))
        state = power_flow.solver_state
    forward_seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        power_flow = jax.block_until_ready(forward(scales, state))
        forward_seconds.append(time.perf_counter() - start)
        state = power_flow.solver_state

    def objective(scale, solver_state):
        solved = solve_one(scale, solver_state)
        return objective_one(solved), (solved.status, solved.solver_state)

    derivative = jax.jit(jax.vmap(jax.value_and_grad(objective, has_aux=True)))
    start = time.perf_counter()
    derivative = derivative.lower(scales, initial_states()).compile()
    ((_, (status, state)), gradient) = jax.block_until_ready(derivative(scales, initial_states()))
    gradient_compile = time.perf_counter() - start
    print(
        f"Gradient: finite={bool(np.all(np.isfinite(gradient)))}, "
        f"compile+first={gradient_compile:.2f}s", flush=True,
    )
    for _ in range(warmups):
        ((_, (status, state)), gradient) = jax.block_until_ready(derivative(scales, state))
    gradient_seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        ((_, (status, state)), gradient) = jax.block_until_ready(derivative(scales, state))
        gradient_seconds.append(time.perf_counter() - start)

    difference_step = jnp.float64(1e-3)
    plus = jax.block_until_ready(forward(scales + difference_step, state))
    minus = jax.block_until_ready(forward(scales - difference_step, plus.solver_state))
    difference = jax.vmap(objective_one)(plus) - jax.vmap(objective_one)(minus)
    difference = np.asarray(difference / (2 * difference_step))
    gradient = np.asarray(gradient)
    finite = bool(np.all(np.isfinite(gradient)))
    gradient_error = None
    if finite and np.all(np.isfinite(difference)):
        gradient_error = float(np.max(np.abs(gradient - difference) / np.maximum(1.0, np.abs(difference))))
    gradient_valid = bool(
        finite and np.all(status.converged)
        and np.all(plus.status.converged) and np.all(minus.status.converged)
        and gradient_error is not None and gradient_error <= 5e-3
    )
    return power_flow, {
        "batch_size": batch_size,
        "batch_points": "identical nominal operating points; independent solver state",
        "forward_compile_first_seconds": forward_compile,
        "gradient_compile_first_seconds": gradient_compile,
        "forward_seconds": forward_seconds,
        "gradient_seconds": gradient_seconds,
        "forward_median_seconds": float(np.median(forward_seconds)),
        "gradient_median_seconds": float(np.median(gradient_seconds)),
        "forward_converged": bool(np.all(power_flow.status.converged)),
        "forward_residual_max": diagnostic_number(np.max(power_flow.status.residual)),
        "gradient_forward_converged": bool(np.all(status.converged)),
        "gradient_finite": finite,
        "finite_difference_step": float(difference_step),
        "finite_difference_converged": bool(np.all(plus.status.converged) and np.all(minus.status.converged)),
        "gradient_max_scaled_error": gradient_error,
        "gradient_error_tolerance": 5e-3,
        "gradient_valid": gradient_valid,
        "gradient_mean": float(gradient.mean()) if finite else None,
        "finite_difference_mean": float(difference.mean()) if np.all(np.isfinite(difference)) else None,
    }


def runtime_record():
    root = Path(__file__).resolve().parents[3]
    source_paths = [
        *root.glob("src/sageflex/networks/*.py"),
        *Path(__file__).resolve().parent.glob("*.py"),
        root / "pyproject.toml", root / "uv.lock",
    ]
    network_files = [
        *root.glob("src/sageflex/data/networks/*/*.csv"),
        *root.glob("src/sageflex/data/networks/*/*.xls"),
        *root.glob("src/sageflex/data/networks/*/*.txt"),
    ]
    packages = ("jax", "jaxlib", "numpy", "scipy", "pandapower", "OpenDSSDirect.py",
        "numba", "spineax", "sparsax", "splineax-klujax", "pardiso-mkl-jax", "mkl",
        "jax-cuda13-plugin", "jax-cuda13-pjrt", "nvidia-cudss-cu12", "nvidia-cudss-cu13")
    installed = {distribution.metadata["Name"].lower() for distribution in metadata.distributions()}
    cpu_model = platform.processor()
    if platform.system() == "Linux":
        cpu_model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    archive_sha256 = os.environ.get("SAGEFLEX_SOURCE_ARCHIVE_SHA256")
    if archive_sha256 is None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        source_origin = {"kind": "git", "commit": commit}
    else:
        commit = None
        source_origin = {"kind": "source_archive", "archive_sha256": archive_sha256,
                         "base_commit": os.environ["SAGEFLEX_SOURCE_BASE_COMMIT"]}
    return {
        "git_commit": commit,
        "source_origin": source_origin,
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(source_paths)},
        "network_files_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(network_files)},
        "python": platform.python_version(), "platform": platform.platform(),
        "device": str(jax.devices()[0]), "device_kind": jax.devices()[0].device_kind,
        "backend": jax.default_backend(), "jax_x64": bool(jax.config.jax_enable_x64),
        "cpu_model": cpu_model,
        # Match import resolution when a virtualenv can also see system
        # distributions. A last-wins dict can report the shadowed old version.
        "versions": {package: metadata.version(package) if package.lower() in installed else None for package in packages},
        "environment": {name: os.environ.get(name) for name in (
            "CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "JAX_ENABLE_COMPILATION_CACHE", "XLA_PYTHON_CLIENT_PREALLOCATE",
            "SPARSAX_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS",
        )},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)
