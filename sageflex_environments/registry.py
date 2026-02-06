"""Explicit environment factory for SAGEflex environments.

This avoids global monkey-patching of ``jaxmarl.make`` while keeping
backward-compatible env IDs.
"""

from __future__ import annotations

import importlib
from typing import Dict, Type

import jaxmarl


CUSTOM_ENVS: Dict[str, str] = {
    "HEMS-v0": "sageflex_environments.hems:HEMS",
    "DistNet-v0": "sageflex_environments.distnet_env:DistNetEnv",
}


def _load_env_class(target: str) -> Type:
    module_path, class_name = target.split(":")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def make_env(env_id: str, **env_kwargs):
    """Create custom envs explicitly, fallback to jaxmarl registry otherwise."""
    if env_id in CUSTOM_ENVS:
        env_cls = _load_env_class(CUSTOM_ENVS[env_id])
        return env_cls(**env_kwargs)
    return jaxmarl.make(env_id, **env_kwargs)

