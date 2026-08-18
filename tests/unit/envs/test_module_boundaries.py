"""Architectural contracts for the split environment implementation."""

import ast
from graphlib import TopologicalSorter
from pathlib import Path

from sageflex.envs import GridEnv as PublicGridEnv
from sageflex.envs import SAGEflexBase as PublicBase
from sageflex.envs.tools.builder import (
    STANDARD_PHYSICAL_STATE_FIELDS,
    EnvironmentBuilder,
)
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.tools.env_base import SAGEflexBase, gather_profile_values
from sageflex.envs.hems import HEMS
from sageflex.envs.grid_env import GridEnv
from sageflex.envs.trans_distnet_env import TransDistNetEnv


def test_env_base_is_the_public_implementation() -> None:
    """The public base points directly to the execution implementation."""
    assert PublicBase is SAGEflexBase
    assert PublicGridEnv is GridEnv
    assert callable(gather_profile_values)
    assert STANDARD_PHYSICAL_STATE_FIELDS == (
        "soc",
        "indoor_temp",
        "previous_generator_power",
    )


def test_env_base_inherits_host_builder_once() -> None:
    """Construction precedes execution without a parallel base-class path."""
    assert SAGEflexBase.__bases__ == (EnvironmentBuilder,)


def test_concrete_environments_are_sibling_grid_subclasses() -> None:
    """Grid models share one readable formulation, not each other's physics."""
    assert GridEnv.__bases__ == (SAGEflexBase,)
    assert HEMS.__bases__ == (GridEnv,)
    assert DistNetEnv.__bases__ == (GridEnv,)
    assert TransDistNetEnv.__bases__ == (GridEnv,)
    problem_methods = {
        "initial_user_state",
        "update_user_state",
        "define_action_spaces",
        "apply_actions",
        "observe",
        "build_network",
        "interpret_network_step",
        "costs",
        "constraints",
        "rewards",
        "termination",
        "transition",
        "telemetry_schema",
        "telemetry",
    }
    assert "State" in GridEnv.__dict__
    assert problem_methods <= GridEnv.__dict__.keys()
    assert {
        "standard_action_spaces",
        "standard_map_actions",
        "standard_observation",
        "standard_network_output",
        "standard_termination",
        "standard_transition",
        "standard_telemetry_schema",
        "standard_telemetry",
    } <= GridEnv.__dict__.keys()
    for env_type in (HEMS, DistNetEnv, TransDistNetEnv):
        assert {
            "build_network",
            "interpret_network_step",
        } <= env_type.__dict__.keys()
        assert "standard_network_output" not in env_type.__dict__


def test_environment_modules_form_an_acyclic_import_graph() -> None:
    """Concrete environments must not be imported by their dependencies."""
    source_dir = Path(__file__).parents[3] / "src" / "sageflex" / "envs"
    module_paths = {path.stem: path for path in source_dir.glob("*.py")}
    dependencies: dict[str, set[str]] = {
        module_name: set() for module_name in module_paths
    }
    for module_name, path in module_paths.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                dependency = node.module.split(".", maxsplit=1)[0]
                if dependency in module_paths:
                    dependencies[module_name].add(dependency)

    # ``static_order`` raises ``CycleError`` with the concrete cycle on failure.
    tuple(TopologicalSorter(dependencies).static_order())
