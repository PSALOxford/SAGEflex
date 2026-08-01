from pathlib import Path
import runpy

import jax
import jax.numpy as jnp
import numpy as np
import pytest


SPIKE_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "architecture"
    / "state_layout_spike.py"
)
SPIKE = runpy.run_path(str(SPIKE_PATH))
CANDIDATES = SPIKE["CANDIDATES"]


def _assert_trees_equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left),
        jax.tree.leaves(right),
        strict=True,
    ):
        np.testing.assert_allclose(left_leaf, right_leaf, rtol=1e-6, atol=1e-6)


def test_novel_devices_have_distinct_explicit_state_shapes():
    dimensions = SPIKE["DIMENSIONS"]
    state = SPIKE["build_candidate_state"]("typed_tuple")
    degrading = state[3]
    thermal = state[4]

    assert degrading.energy_fraction.dtype == jnp.float32
    assert degrading.energy_fraction.shape == (dimensions.degrading_batteries,)
    assert degrading.capacity_fraction.dtype == jnp.float32
    assert degrading.capacity_fraction.shape == (
        dimensions.degrading_batteries,
    )
    assert thermal.layer_temp_degC.dtype == jnp.float32
    assert thermal.layer_temp_degC.shape == (dimensions.thermal_stores, 3)
    assert thermal.compressor_on.dtype == jnp.bool_
    assert thermal.compressor_on.shape == (dimensions.thermal_stores,)


def test_all_candidates_have_identical_eager_physics_and_observations():
    actions = SPIKE["initial_actions"]()
    observations = []

    for candidate in CANDIDATES:
        state = SPIKE["build_candidate_state"](candidate)
        next_state, observation = SPIKE["TRANSITIONS"][candidate](state, actions)
        observations.append(np.asarray(observation))
        np.testing.assert_allclose(
            observation,
            SPIKE["canonical_observation"](candidate, next_state),
        )
        assert observation.dtype == jnp.float32
        assert observation.shape == (416,)

    np.testing.assert_allclose(observations[0], observations[1])
    np.testing.assert_allclose(observations[0], observations[2])


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_candidate_rollout_has_identical_eager_and_jit_results(candidate):
    state = SPIKE["build_candidate_state"](candidate)
    actions = SPIKE["initial_actions"]()
    batched_state = SPIKE["_batched_tree"](state, 2)
    batched_actions = SPIKE["_batched_tree"](actions, 2)
    rollout = SPIKE["build_batched_rollout"](candidate, 3)

    eager = rollout(batched_state, batched_actions)
    compiled = jax.jit(rollout)(batched_state, batched_actions)

    _assert_trees_equal(eager, compiled)


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_current_checkpoint_round_trip_is_exact(candidate):
    state = SPIKE["build_candidate_state"](candidate)

    assert SPIKE["_legacy_round_trip"](candidate, state) is True


def test_exact_size_candidates_avoid_dense_gather_and_scatter():
    actions = SPIKE["initial_actions"]()
    primitive_counts = {}

    for candidate in CANDIDATES:
        state = SPIKE["build_candidate_state"](candidate)
        rollout = SPIKE["build_batched_rollout"](candidate, 2)
        jaxpr = jax.make_jaxpr(rollout)(
            SPIKE["_batched_tree"](state, 2),
            SPIKE["_batched_tree"](actions, 2),
        )
        primitive_counts[candidate] = SPIKE["_primitive_histogram"](jaxpr)

    assert primitive_counts["typed_tuple"]["gather"] == 0
    assert primitive_counts["typed_tuple"]["scatter"] == 0
    assert primitive_counts["frozen_tree"]["gather"] == 0
    assert primitive_counts["frozen_tree"]["scatter"] == 0
    assert primitive_counts["arrays_plus_extensions"]["gather"] == 3
    assert primitive_counts["arrays_plus_extensions"]["scatter"] == 3


def test_hybrid_preserves_current_paths_at_a_measured_payload_cost():
    tree_metrics = SPIKE["_tree_metrics"]
    typed = tree_metrics(SPIKE["build_candidate_state"]("typed_tuple"))
    frozen = tree_metrics(SPIKE["build_candidate_state"]("frozen_tree"))
    hybrid = tree_metrics(
        SPIKE["build_candidate_state"]("arrays_plus_extensions")
    )

    assert typed["payload_bytes"] == frozen["payload_bytes"] == 1544
    assert hybrid["payload_bytes"] == 3880
    assert hybrid["checkpoint_paths"][:3] == [
        ".soc",
        ".indoor_temp",
        ".gen_p_prev",
    ]
    assert typed["checkpoint_paths"][0] == "[0].soc"
    assert frozen["checkpoint_paths"][0] == "['battery'].soc"
