import textwrap
from pathlib import Path

import pytest

from sageflex.utils.config_loader import (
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


def _valid_raw_config(algorithm: str = "ippo") -> dict:
    return {
        "algorithm": algorithm,
        "env_name": "hems",
        "agent_configs": [
            {
                "agent_name": "home_0",
                "devices": [
                    {"type": "battery", "device_name": "battery_main"},
                    {"type": "demand", "device_name": "demand_main", "peak_power_kW": 4.0},
                    {"type": "solar", "device_name": "solar_main", "peak_power_kW": 3.0},
                ],
            }
        ],
        "episode_length": 4,
        "episodes_per_batch": 1,
        "profile_data": {
            "path": "dataset",
            "shared": {
                "agent": False,
                "demand": False,
                "solar": False,
            },
        },
    }


def _write_config_dict(tmp_path: Path, config: dict) -> Path:
    return _write_config(tmp_path, f"config = {config!r}")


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
    raw = _valid_raw_config("primal_dual_marl")
    del raw["agent_configs"]
    with pytest.raises(ValueError, match="agent_configs must be provided"):
        _populate_dataclass(PrimalDualTrainingConfig, raw)


def test_populate_dataclass_requires_explicit_environment_name():
    raw = _valid_raw_config()
    del raw["env_name"]

    with pytest.raises(ValueError, match="Unknown config.env_name=None"):
        _populate_dataclass(IPPOTrainingConfig, raw)


@pytest.mark.parametrize("env_name", ["", "HEMS", " hems", "unknown"])
def test_populate_dataclass_rejects_noncanonical_environment_name(env_name):
    raw = _valid_raw_config()
    raw["env_name"] = env_name

    with pytest.raises(
        ValueError,
        match="Available environments: distnet, hems, trans_distnet",
    ):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_sets_fields_without_rewriting_algorithm():
    raw = _valid_raw_config("primal_dual_marl")
    raw["seed"] = 99
    raw["episode_length"] = 96
    raw["episodes_per_batch"] = 7
    config = _populate_dataclass(PrimalDualTrainingConfig, raw)

    assert config.algorithm == "primal_dual_marl"
    assert config.seed == 99
    assert config.episode_length == 96
    assert config.episodes_per_batch == 7
    assert config.profile_data == raw["profile_data"]


def test_populate_dataclass_requires_explicit_episodes_per_batch():
    raw = _valid_raw_config()
    del raw["episodes_per_batch"]

    with pytest.raises(ValueError, match="episodes_per_batch must be set"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_requires_explicit_episode_length():
    raw = _valid_raw_config()
    del raw["episode_length"]

    with pytest.raises(ValueError, match="episode_length must be a positive integer"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_requires_explicit_profile_data():
    raw = _valid_raw_config()
    del raw["profile_data"]

    with pytest.raises(ValueError, match="profile_data must be a non-empty dict"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_rejects_non_dict_profile_data():
    raw = _valid_raw_config()
    raw["profile_data"] = []

    with pytest.raises(ValueError, match="profile_data must be a non-empty dict"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_does_not_rewrite_policy_variant():
    raw = _valid_raw_config("primal_dual_marl")
    raw["policy_variant"] = "  MAPPO_HET  "
    config = _populate_dataclass(PrimalDualTrainingConfig, raw)

    assert config.policy_variant == "  MAPPO_HET  "


def test_populate_dataclass_counts_agents_from_agent_configs():
    raw = _valid_raw_config()
    raw["agent_configs"] = [
        {
            "agent_name": f"home_{index}",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
            ],
        }
        for index in range(3)
    ]
    config = _populate_dataclass(IPPOTrainingConfig, raw)

    assert config.num_agents == 3


def test_populate_dataclass_rejects_unknown_keys():
    raw = _valid_raw_config()
    raw["nonexistent_field"] = "invalid"

    with pytest.raises(ValueError, match="Unknown config fields.*nonexistent_field"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_validates_data_storage():
    raw = _valid_raw_config()
    raw["data_storage"] = "cache"

    with pytest.raises(ValueError, match="data_storage"):
        _populate_dataclass(IPPOTrainingConfig, raw)


@pytest.mark.parametrize("mode", ["offline", "online"])
def test_enabled_tracking_requires_an_explicit_entity(mode):
    raw = _valid_raw_config()
    raw["tracking_mode"] = mode

    with pytest.raises(ValueError, match="tracking_entity"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_enabled_tracking_accepts_an_explicit_entity():
    raw = _valid_raw_config()
    raw["tracking_mode"] = "offline"
    raw["tracking_entity"] = "research-group"

    config = _populate_dataclass(IPPOTrainingConfig, raw)

    assert config.tracking_entity == "research-group"


# ==============================================================================
# load_config
# ==============================================================================

def test_load_config_dispatches_to_primal_dual(tmp_path):
    cfg = _write_config_dict(tmp_path, _valid_raw_config("primal_dual_marl"))
    assert isinstance(load_config(str(cfg)), PrimalDualTrainingConfig)


def test_load_config_dispatches_to_ippo(tmp_path):
    cfg = _write_config_dict(tmp_path, _valid_raw_config())
    config = load_config(str(cfg))
    assert isinstance(config, IPPOTrainingConfig)
    assert config.source_path == str(cfg.resolve())


def test_source_path_is_loader_owned_and_not_a_config_field(tmp_path):
    raw = _valid_raw_config()
    raw["source_path"] = "/tmp/injected.py"
    cfg = _write_config_dict(tmp_path, raw)

    with pytest.raises(ValueError, match="Unknown config fields.*source_path"):
        load_config(str(cfg))


def test_load_config_rejects_policy_variant_as_algorithm(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {
            "algorithm": "mappo_het",
            "agent_configs": [{"agent_name": "a", "devices": []}],
        }
    """)
    with pytest.raises(ValueError, match="Available algorithms"):
        load_config(str(cfg))


def test_load_config_unknown_algorithm_raises(tmp_path):
    cfg = _write_config(tmp_path, """
        config = {
            "algorithm": "unknown_algo",
            "agent_configs": [{"agent_name": "a", "devices": []}],
        }
    """)
    with pytest.raises(ValueError, match="Unknown algorithm"):
        load_config(str(cfg))


@pytest.mark.parametrize("algorithm", ["IPPO", " ippo", "ippo "])
def test_load_config_requires_exact_algorithm_name(tmp_path, algorithm):
    cfg = _write_config_dict(tmp_path, _valid_raw_config(algorithm))

    with pytest.raises(ValueError, match="Unknown algorithm"):
        load_config(str(cfg))
