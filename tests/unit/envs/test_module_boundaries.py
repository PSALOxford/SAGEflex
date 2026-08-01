"""Architectural contracts for the split environment implementation."""

import ast
from graphlib import TopologicalSorter
from pathlib import Path

from sageflex.envs.builder import EnvironmentBuilder
from sageflex.envs.env_base import (
    AgentStepMetrics,
    BlockBatchSignature,
    BlockLeafSignature,
    DeviceStep,
    EnvParams,
    EpisodeStep,
    SAGEflexBase,
    STANDARD_PHYSICAL_STATE_FIELDS,
    StepBuffers,
    gather_profile_values,
)
from sageflex.envs.kernel import (
    SAGEflexBase as KernelBase,
    gather_profile_values as kernel_gather_profile_values,
)
from sageflex.envs.types import (
    AgentStepMetrics as ProtocolAgentStepMetrics,
    BlockBatchSignature as ProtocolBlockBatchSignature,
    BlockLeafSignature as ProtocolBlockLeafSignature,
    DeviceStep as ProtocolDeviceStep,
    EnvParams as ProtocolEnvParams,
    EpisodeStep as ProtocolEpisodeStep,
    StepBuffers as ProtocolStepBuffers,
)


def test_env_base_is_an_explicit_export_facade() -> None:
    """The stable import surface contains aliases, not duplicate implementations."""
    assert SAGEflexBase is KernelBase
    assert gather_profile_values is kernel_gather_profile_values
    assert AgentStepMetrics is ProtocolAgentStepMetrics
    assert BlockBatchSignature is ProtocolBlockBatchSignature
    assert BlockLeafSignature is ProtocolBlockLeafSignature
    assert DeviceStep is ProtocolDeviceStep
    assert EnvParams is ProtocolEnvParams
    assert EpisodeStep is ProtocolEpisodeStep
    assert StepBuffers is ProtocolStepBuffers
    assert STANDARD_PHYSICAL_STATE_FIELDS == (
        "soc",
        "indoor_temp",
        "gen_p_prev",
    )


def test_jax_kernel_inherits_host_builder_once() -> None:
    """Construction precedes the runtime kernel without a parallel class path."""
    assert KernelBase.__bases__ == (EnvironmentBuilder,)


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
