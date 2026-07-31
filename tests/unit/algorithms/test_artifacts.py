import json
from pathlib import Path

import numpy as np
import pytest

from sageflex.utils.artifacts import (
    build_artifact_stem,
    build_run_tag,
    load_model,
    save_history,
    save_model,
    select_validation_checkpoint,
)


# ==============================================================================
# build_run_tag
# ==============================================================================

def test_build_run_tag_no_constraints():
    assert build_run_tag("ieee13", 5) == "ieee13_unconstrained_nagents5"


def test_build_run_tag_with_active_constraints():
    tag = build_run_tag("ieee13", 3, {"soc_step": 1.0, "substation": 2.0, "temp": 0.0})
    # temp is zero so excluded; remaining sorted alphabetically
    assert tag == "ieee13_soc_step+substation_nagents3"


def test_build_run_tag_all_zero_constraints_treated_as_unconstrained():
    assert build_run_tag("hems", 2, {"soc_step": 0.0}) == "hems_unconstrained_nagents2"


def test_build_run_tag_uses_explicit_artifact_tag():
    assert (
        build_run_tag(
            "trans_distnet",
            3,
            {"distribution_voltage": 1.0, "transmission_lineflow": 1.0},
            artifact_tag="network constrained",
        )
        == "trans_distnet_network_constrained_nagents3"
    )


# ==============================================================================
# build_artifact_stem
# ==============================================================================

def test_build_artifact_stem_without_policy_variant():
    assert build_artifact_stem("ippo", "continuous", "tag") == "rl_ippo_continuous_tag"


def test_build_artifact_stem_with_policy_variant():
    stem = build_artifact_stem("primal_dual_marl", "continuous", "tag", policy_variant="mappo_het")
    assert stem == "rl_primal_dual_marl_mappo_het_continuous_tag"


# ==============================================================================
# save_model / load_model
# ==============================================================================

def test_save_and_load_model_roundtrip(tmp_path):
    params = {"w": np.array([1.0, 2.0, 3.0])}
    path, meta_path = save_model(params, "stem", str(tmp_path))

    assert Path(path).exists()
    assert meta_path is None

    loaded = load_model(path, params)
    np.testing.assert_array_equal(loaded["w"], params["w"])


def test_save_model_with_metadata_writes_json(tmp_path):
    params = {"w": np.array([1.0])}
    _, meta_path = save_model(params, "stem", str(tmp_path), metadata={"run": "test"})

    assert meta_path is not None
    meta = json.loads(Path(meta_path).read_text())
    assert meta["run"] == "test"
    assert meta["artifact_stem"] == "stem"
    assert "saved_unix_time" in meta


def test_save_model_creates_checkpoints_subdir(tmp_path):
    params = {"w": np.array([0.0])}
    path, _ = save_model(params, "stem", str(tmp_path))
    assert Path(path).parent.name == "checkpoints"


def test_validation_metrics_select_a_checkpoint_without_test_data():
    selected = select_validation_checkpoint(
        [
            {
                "checkpoint": "checkpoints/update_10.msgpack",
                "split": "validation",
                "metrics": {"economic_cost": 12.0},
            },
            {
                "checkpoint": "checkpoints/update_20.msgpack",
                "split": "validation",
                "metrics": {"economic_cost": 9.0},
            },
        ],
        metric="economic_cost",
    )

    assert selected == "checkpoints/update_20.msgpack"


def test_checkpoint_selection_rejects_test_metrics():
    with pytest.raises(PermissionError, match="validation results only"):
        select_validation_checkpoint(
            [
                {
                    "checkpoint": "checkpoints/update_20.msgpack",
                    "split": "test",
                    "metrics": {"economic_cost": 8.0},
                }
            ],
            metric="economic_cost",
        )


# ==============================================================================
# save_history
# ==============================================================================

def test_save_history_writes_npz(tmp_path):
    history = {"cost": [1.0, 2.0, 3.0], "entropy": [0.5, 0.4, 0.3]}
    path = save_history(history, "stem", str(tmp_path))

    assert Path(path).exists()
    data = np.load(path)
    np.testing.assert_array_equal(data["cost"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(data["entropy"], [0.5, 0.4, 0.3])


def test_save_history_creates_results_subdir(tmp_path):
    path = save_history({"x": [1.0]}, "stem", str(tmp_path))
    assert Path(path).parent.name == "results"
