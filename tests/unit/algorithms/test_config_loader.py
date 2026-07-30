import textwrap
from pathlib import Path

import pytest

from sageflex.utils.config_loader import (
    _normalize_algorithm_name,
    _load_raw_config,
    _populate_dataclass,
    load_config,
)
from sageflex.algorithms.ippo import TrainingConfig as IPPOTrainingConfig
from sageflex.algorithms.primal_dual_marl import TrainingConfig as PrimalDualTrainingConfig


def _write_config(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "cfg.py"
    p.write_text(textwrap.dedent(body))
    return p


# ==============================================================================
# _normalize_algorithm_name
# ==============================================================================

def test_normalize_algorithm_name_strips_whitespace_and_lowercases():
    assert _normalize_algorithm_name("  IPPO  ") == "ippo"
    assert _normalize_algorithm_name("Primal_Dual_MARL") == "primal_dual_marl"


# ==============================================================================
# _load_raw_config
# ==============================================================================

def test_load_raw_config_returns_config_dict(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {"algorithm": "ippo", "seed": 7}
    """)
    raw = _load_raw_config(str(cfg))
    assert raw["algorithm"] == "ippo"
    assert raw["seed"] == 7


def test_load_raw_config_nonexistent_path_raises(tmp_path):
    with pytest.raises((ImportError, Exception)):
        _load_raw_config(str(tmp_path / "does_not_exist.py"))


# ==============================================================================
# _populate_dataclass
# ==============================================================================

def test_populate_dataclass_missing_agent_configs_raises():
    with pytest.raises(ValueError, match="agent_configs must be provided"):
        _populate_dataclass(PrimalDualTrainingConfig, {"algorithm": "primal_dual_marl"})


def test_populate_dataclass_sets_fields_and_normalizes_algorithm():
    raw = {
        "algorithm": "  PRIMAL_DUAL_MARL  ",
        "agent_configs": [{"agent_name": "a", "devices": []}],
        "episodes_per_batch": 1,
        "seed": 99,
    }
    config = _populate_dataclass(PrimalDualTrainingConfig, raw)
    assert config.algorithm == "primal_dual_marl"
    assert config.seed == 99


def test_populate_dataclass_maps_batch_size_alias():
    raw = {
        "algorithm": "primal_dual_marl",
        "agent_configs": [{"agent_name": "a", "devices": []}],
        "batch_size": 7,
    }
    config = _populate_dataclass(PrimalDualTrainingConfig, raw)
    assert config.episodes_per_batch == 7


def test_populate_dataclass_maps_num_envs_alias():
    raw = {
        "algorithm": "ippo",
        "agent_configs": [{"agent_name": "a", "devices": []}],
        "num_envs": 11,
    }
    config = _populate_dataclass(IPPOTrainingConfig, raw)
    assert config.episodes_per_batch == 11


def test_populate_dataclass_normalizes_policy_variant():
    raw = {
        "algorithm": "primal_dual_marl",
        "policy_variant": "  MAPPO_HET  ",
        "agent_configs": [{"agent_name": "a", "devices": []}],
        "episodes_per_batch": 1,
    }
    config = _populate_dataclass(PrimalDualTrainingConfig, raw)
    assert config.policy_variant == "mappo_het"


def test_populate_dataclass_counts_agents_from_agent_configs():
    agents = [{"agent_name": f"a{i}", "devices": []} for i in range(3)]
    config = _populate_dataclass(
        IPPOTrainingConfig,
        {"algorithm": "ippo", "agent_configs": agents, "episodes_per_batch": 1},
    )
    assert config.num_agents == 3


def test_populate_dataclass_ignores_unknown_keys():
    raw = {
        "algorithm": "ippo",
        "agent_configs": [{"agent_name": "a", "devices": []}],
        "episodes_per_batch": 1,
        "nonexistent_field": "ignored",
    }
    config = _populate_dataclass(IPPOTrainingConfig, raw)
    assert not hasattr(config, "nonexistent_field")


# ==============================================================================
# load_config
# ==============================================================================

def test_load_config_dispatches_to_primal_dual(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {
            "algorithm": "primal_dual_marl",
            "agent_configs": [{"agent_name": "a", "devices": []}],
            "episodes_per_batch": 1,
        }
    """)
    assert isinstance(load_config(str(cfg)), PrimalDualTrainingConfig)


def test_load_config_dispatches_to_ippo(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {
            "algorithm": "ippo",
            "agent_configs": [{"agent_name": "a", "devices": []}],
            "episodes_per_batch": 1,
        }
    """)
    assert isinstance(load_config(str(cfg)), IPPOTrainingConfig)


def test_load_config_mappo_variant_raises_helpful_error(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {
            "algorithm": "mappo_het",
            "agent_configs": [{"agent_name": "a", "devices": []}],
        }
    """)
    with pytest.raises(ValueError, match="policy_variant"):
        load_config(str(cfg))


def test_load_config_unknown_algorithm_raises(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {
            "algorithm": "unknown_algo",
            "agent_configs": [{"agent_name": "a", "devices": []}],
        }
    """)
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        load_config(str(cfg))
