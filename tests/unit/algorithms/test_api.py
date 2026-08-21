"""Contract tests for the static algorithm boundary."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms import api as algorithm_api
from sageflex.algorithms.api import (
    AlgorithmDefinition,
    PolicyEpisodeContext,
    EnvironmentMetadata,
    MetricsToTrack,
    PolicyArtifact,
    PolicyDiagnostics,
    TrainingMetrics,
    align_constraint_weights,
    build_environment_metadata,
    require_algorithm_definition,
)
from sageflex.envs.types import ArraySpec


class _ExampleAlgorithmConfig:
    pass


def _build_example_learner(config, environment):
    del config, environment
    return None


def _load_example_policy(artifact, metadata):
    del artifact, metadata
    return None


def _decode_example_policy_config(version, document):
    del version
    return dict(document)


EXAMPLE_ALGORITHM = AlgorithmDefinition(
    name="example",
    config_class=_ExampleAlgorithmConfig,
    build_learner=_build_example_learner,
    load_policy=_load_example_policy,
    decode_policy_config=_decode_example_policy_config,
    constraint_mode="soft",
    metrics_to_track=MetricsToTrack(required=("cost",)),
)


def test_algorithm_definition_is_a_direct_reproducible_reference() -> None:
    assert require_algorithm_definition(EXAMPLE_ALGORITHM) is EXAMPLE_ALGORITHM
    with pytest.raises(TypeError, match="config.algorithm"):
        require_algorithm_definition("example")


def test_constraint_weights_are_exact_finite_and_non_negative() -> None:
    assert align_constraint_weights(
        {"soc": 2.0},
        ("soc", "temp"),
        field_name="constraint_penalties",
    ) == (2.0, 0.0)
    with pytest.raises(ValueError, match="Unknown constraint_penalties"):
        align_constraint_weights(
            {"typo": 1.0},
            ("soc",),
            field_name="constraint_penalties",
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        align_constraint_weights(
            {"soc": np.nan},
            ("soc",),
            field_name="constraint_penalties",
        )


def _metadata(
    *,
    action_type: str = "continuous",
    observation_shapes: tuple[tuple[int, ...], ...] = ((4,), (4,)),
    action_shapes: tuple[tuple[int, ...], ...] = ((2,), (2,)),
    action_dtypes: tuple[np.dtype, ...] | None = None,
    action_cardinalities: tuple[tuple[int, ...], ...] | None = None,
) -> EnvironmentMetadata:
    names = tuple(f"agent_{index}" for index in range(len(action_shapes)))
    if action_dtypes is None:
        dtype = np.float32 if action_type == "continuous" else np.int32
        action_dtypes = tuple(np.dtype(dtype) for _ in names)
    if action_cardinalities is None:
        action_cardinalities = (
            tuple(() for _ in names)
            if action_type == "continuous"
            else tuple(
                tuple(5 for _ in range(shape[0]))
                for shape in action_shapes
            )
        )
    return EnvironmentMetadata(
        environment_name="example",
        network_name="example_network",
        agent_names=names,
        observation_specs=tuple(
            ArraySpec(shape, np.dtype(np.float32))
            for shape in observation_shapes
        ),
        action_specs=tuple(
            ArraySpec(shape, dtype)
            for shape, dtype in zip(
                action_shapes,
                action_dtypes,
                strict=True,
            )
        ),
        global_observation_spec=ArraySpec((8,), np.dtype(np.float32)),
        action_type=action_type,
        action_cardinalities=action_cardinalities,
        agent_constraint_names=("soc_step",),
        global_constraint_names=("substation",),
    )


class _MetadataEnv:
    network_name = "example_network"
    agents = ["home_0", "home_1"]
    action_type = "continuous"
    action_spaces = {
        "home_0": SimpleNamespace(shape=(1,), dtype=np.float32),
        "home_1": SimpleNamespace(shape=(2,), dtype=np.float32),
    }
    agent_constraint_names = ["soc"]
    global_constraint_names = ["substation"]

    def observation_spec(self):
        return {
            "home_0": ArraySpec((3,), np.dtype(np.float32)),
            "home_1": ArraySpec((4,), np.dtype(np.float32)),
        }

    def action_spec(self):
        return {
            "home_0": ArraySpec((1,), np.dtype(np.float32)),
            "home_1": ArraySpec((2,), np.dtype(np.float32)),
        }

    def time_step_spec(self):
        return SimpleNamespace(
            global_observation=ArraySpec((7,), np.dtype(np.float32))
        )


def test_build_environment_metadata_preserves_agent_order_and_exact_specs(monkeypatch):
    monkeypatch.setattr(algorithm_api, "validate_env", lambda env: None)

    metadata = build_environment_metadata(_MetadataEnv())

    assert metadata.agent_names == ("home_0", "home_1")
    assert tuple(spec.shape for spec in metadata.observation_specs) == (
        (3,),
        (4,),
    )
    assert tuple(spec.shape for spec in metadata.action_specs) == ((1,), (2,))
    assert metadata.action_cardinalities == ((), ())
    assert metadata.global_observation_spec.shape == (7,)


def test_build_environment_metadata_records_discrete_cardinalities(monkeypatch):
    monkeypatch.setattr(algorithm_api, "validate_env", lambda env: None)
    env = _MetadataEnv()
    env.action_type = "discrete"
    env.action_spaces = {
        "home_0": SimpleNamespace(num_categories=np.array([5], dtype=np.int32)),
        "home_1": SimpleNamespace(
            num_categories=np.array([3, 7], dtype=np.int32)
        ),
    }
    env.action_spec = lambda: {
        "home_0": ArraySpec((1,), np.dtype(np.int32)),
        "home_1": ArraySpec((2,), np.dtype(np.int32)),
    }

    metadata = build_environment_metadata(env)

    assert metadata.action_cardinalities == ((5,), (3, 7))


def test_context_policy_diagnostics_and_metrics_are_small_jittable_pytrees() -> None:
    context = PolicyEpisodeContext(
        episode_index=jnp.asarray([2, 3], dtype=jnp.int32),
        source_block_id=jnp.asarray([10, 11], dtype=jnp.int32),
    )
    diagnostics = PolicyDiagnostics(
        agent_diagnostics=jnp.ones((2, 1), dtype=jnp.float32)
    )
    metrics = TrainingMetrics(
        metric_values=jnp.asarray([1.0, 3.0], dtype=jnp.float32)
    )

    next_context, next_info, next_metrics = jax.jit(
        lambda ctx, policy_diagnostics, train_metrics: (
            ctx.replace(episode_index=ctx.episode_index + 1),
            policy_diagnostics.replace(
                agent_diagnostics=(
                    policy_diagnostics.agent_diagnostics * 2.0
                )
            ),
            train_metrics.replace(
                metric_values=train_metrics.metric_values + 1.0
            ),
        )
    )(context, diagnostics, metrics)

    np.testing.assert_array_equal(next_context.episode_index, [3, 4])
    np.testing.assert_array_equal(
        next_info.agent_diagnostics, [[2.0], [2.0]]
    )
    np.testing.assert_array_equal(next_metrics.metric_values, [2.0, 4.0])


def test_policy_artifact_is_frozen_and_requires_saved_parameters() -> None:
    artifact = PolicyArtifact(
        algorithm="ippo",
        parameter_bytes=b"parameters",
        policy_config=("hidden_dim", 64),
    )
    with pytest.raises(FrozenInstanceError):
        artifact.parameter_bytes = b""

    with pytest.raises(ValueError, match="parameter bytes"):
        PolicyArtifact(algorithm="ippo", parameter_bytes=b"", policy_config=())
