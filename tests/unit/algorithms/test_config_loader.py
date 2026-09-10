import textwrap
from pathlib import Path
import sys

import pytest

from sageflex.utils.config_loader import (
    _load_raw_config,
    _populate_dataclass,
    load_config,
)
from sageflex.algorithms.ippo import (
    IPPO_DEFINITION,
    PRDL_IPPO_DEFINITION,
    PrimalDualTrainingConfig,
    TrainingConfig as IPPOTrainingConfig,
)
from sageflex.envs import HEMS
from sageflex.experiments.provenance import resolved_config_document


def _write_config(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "cfg.py"
    p.write_text(textwrap.dedent(body))
    return p


def _valid_raw_config(algorithm=IPPO_DEFINITION) -> dict:
    config = {
        "data_path": "test",
        "algorithm": algorithm,
        "environment": HEMS,
        "selection_strategy": "final",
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
        "hours": 1,
        "dt": 0.25,
        "num_parallel_envs": 1,
        "profile_assignments": {
            "assignment": {
                "agents": "unique",
                "devices": {"demand": "unique", "solar": "unique"},
                "network": {},
            },
            "assignment_seed": 42,
        },
    }
    if algorithm.name in {"ippo", "prdl-ippo"}:
        config["steps_per_environment_per_update"] = 4
    if algorithm.name == "prdl-ippo":
        config["feasibility_tolerance"] = 1e-3
    return config


def test_constraint_mode_is_derived_from_algorithm():
    assert _populate_dataclass(
        IPPOTrainingConfig, _valid_raw_config()
    ).constraint_mode == "soft"
    assert _populate_dataclass(
        PrimalDualTrainingConfig, _valid_raw_config(PRDL_IPPO_DEFINITION)
    ).constraint_mode == "hard"


def test_user_config_cannot_override_derived_constraint_mode():
    raw = _valid_raw_config()
    raw["constraint_mode"] = "hard"
    with pytest.raises(ValueError, match="derived from config.algorithm"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_data_path_is_only_a_repository_data_subpath():
    for invalid in ("/tmp/profiles", "data/hems", "../hems"):
        raw = _valid_raw_config()
        raw["data_path"] = invalid
        with pytest.raises((TypeError, ValueError), match="data_path"):
            _populate_dataclass(IPPOTrainingConfig, raw)


def test_inherited_example_configs_honor_their_explicit_data_path(tmp_path):
    import shutil

    source = Path(__file__).resolve().parents[3] / "conf" / "hems"
    copies = tmp_path / "hems"
    shutil.copytree(source, copies)
    for name in (
        "ippo_500", "mappo_500", "mappo_smoke", "qmix_smoke",
        "prdl_ippo_500", "prdl_mappo_500", "prdl_mappo_smoke",
        "prdl_qmix", "prdl_qmix_smoke",
    ):
        config_path = copies / f"{name}.py"
        config_path.write_text(config_path.read_text().replace(
            '"data_path": "hems"', '"data_path": "research-data"', 1,
        ))
        assert load_config(str(config_path)).data_path == "research-data", name


def test_hard_constraint_mode_rejects_fixed_penalties():
    hard = _valid_raw_config(PRDL_IPPO_DEFINITION)
    hard["constraint_penalties"] = {"soc_step": 1.0}

    with pytest.raises(ValueError, match="does not use constraint_penalties"):
        _populate_dataclass(PrimalDualTrainingConfig, hard)


def test_ippo_run_config_requires_complete_episode_rollouts():
    soft = _valid_raw_config()
    soft["steps_per_environment_per_update"] = 2

    with pytest.raises(ValueError, match="complete episodes"):
        _populate_dataclass(IPPOTrainingConfig, soft)


def _write_config_dict(tmp_path: Path, config: dict) -> Path:
    serializable = dict(config)
    environment_class = serializable.pop("environment", None)
    if environment_class is not HEMS:
        raise ValueError("This config fixture supports only the built-in HEMS class.")
    algorithm = serializable.pop("algorithm")
    definitions = {
        "ippo": "IPPO_DEFINITION",
        "prdl-ippo": "PRDL_IPPO_DEFINITION",
    }
    definition_name = definitions.get(getattr(algorithm, "name", None))
    if definition_name is None:
        raise ValueError("This fixture supports the two built-in IPPO definitions.")
    return _write_config(
        tmp_path,
        "from sageflex.algorithms.ippo import (\n"
        "    IPPO_DEFINITION, PRDL_IPPO_DEFINITION,\n"
        ")\n"
        "from sageflex.envs import HEMS\n\n"
        f"config = {serializable!r}\n"
        f"config['algorithm'] = {definition_name}\n"
        "config['environment'] = HEMS\n",
    )


# ==============================================================================
# _load_raw_config
# ==============================================================================

def test_load_raw_config_returns_config_dict(tmp_path):
    cfg = _write_config(tmp_path, """
        from sageflex.algorithms.ippo import IPPO_DEFINITION

        config = {"algorithm": IPPO_DEFINITION, "seed": 7}
    """)
    raw = _load_raw_config(str(cfg))
    assert raw["algorithm"] is IPPO_DEFINITION
    assert raw["seed"] == 7


def test_load_config_selects_one_config_local_environment_file(tmp_path):
    environment_module = tmp_path / "my_environment.py"
    environment_module.write_text(
        textwrap.dedent(
            """
            from sageflex.envs import HEMS


            class MyEnvironment(HEMS):
                pass
            """
        )
    )
    raw = _valid_raw_config()
    raw.pop("environment")
    raw.pop("algorithm")
    config_path = _write_config(
        tmp_path,
        f"""
        from sageflex.algorithms.ippo import IPPO_DEFINITION
        from my_environment import MyEnvironment

        config = {raw!r}
        config["algorithm"] = IPPO_DEFINITION
        config["environment"] = MyEnvironment
        """,
    )

    config = load_config(str(config_path))
    document = resolved_config_document(config)

    assert config.environment.__name__ == "MyEnvironment"
    assert document["environment"] == {
        "callable": "my_environment:MyEnvironment"
    }
    assert "my_environment" not in sys.modules


def test_load_raw_config_nonexistent_path_raises(tmp_path):
    with pytest.raises((ImportError, Exception)):
        _load_raw_config(str(tmp_path / "does_not_exist.py"))


# ==============================================================================
# _populate_dataclass
# ==============================================================================

def test_populate_dataclass_missing_agent_configs_raises():
    raw = _valid_raw_config(PRDL_IPPO_DEFINITION)
    del raw["agent_configs"]
    with pytest.raises(ValueError, match="agent_configs must be provided"):
        _populate_dataclass(PrimalDualTrainingConfig, raw)


def test_populate_dataclass_requires_explicit_environment():
    raw = _valid_raw_config()
    del raw["environment"]

    with pytest.raises(TypeError, match="config.environment"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_rejects_non_environment_class():
    raw = _valid_raw_config()
    raw["environment"] = object

    with pytest.raises(TypeError, match="must inherit"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_sets_fields_without_rewriting_algorithm():
    raw = _valid_raw_config(PRDL_IPPO_DEFINITION)
    raw["seed"] = 99
    raw["hours"] = 24
    raw["dt"] = 0.25
    raw["steps_per_environment_per_update"] = 96
    raw["num_parallel_envs"] = 7
    config = _populate_dataclass(PrimalDualTrainingConfig, raw)

    assert config.algorithm is PRDL_IPPO_DEFINITION
    assert config.algorithm_name == "prdl-ippo"
    assert config.seed == 99
    assert config.episode_length == 96
    assert config.num_parallel_envs == 7
    assert config.profile_assignments == raw["profile_assignments"]


def test_populate_dataclass_requires_explicit_num_parallel_envs():
    raw = _valid_raw_config()
    del raw["num_parallel_envs"]

    with pytest.raises(ValueError, match="num_parallel_envs must be set"):
        _populate_dataclass(IPPOTrainingConfig, raw)

    raw["episodes_per_batch"] = 1
    with pytest.raises(
        ValueError,
        match="episodes_per_batch was renamed to config.num_parallel_envs",
    ):
        _populate_dataclass(IPPOTrainingConfig, raw)

    del raw["episodes_per_batch"]
    raw["rollout_steps"] = 4
    with pytest.raises(
        ValueError,
        match="rollout_steps was renamed to.*steps_per_environment_per_update",
    ):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_derives_episode_length_from_required_hours_and_dt():
    raw = _valid_raw_config()
    config = _populate_dataclass(IPPOTrainingConfig, raw)

    assert config.hours == 1.0
    assert config.dt == 0.25
    assert config.episode_length == 4
    assert resolved_config_document(config)["episode_length"] == 4

    raw["episode_length"] = 4
    with pytest.raises(ValueError, match="episode_length is derived"):
        _populate_dataclass(IPPOTrainingConfig, raw)

    del raw["episode_length"]
    del raw["dt"]
    with pytest.raises(ValueError, match="top-level hours and dt"):
        _populate_dataclass(IPPOTrainingConfig, raw)

    raw["dt"] = 0.3
    with pytest.raises(ValueError, match="hours / dt must be a positive integer"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_rejects_duplicate_env_horizon_fields():
    raw = _valid_raw_config()
    raw["environment_options"] = {"dt": 0.25}

    with pytest.raises(ValueError, match="top-level fields"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_requires_explicit_profile_data():
    raw = _valid_raw_config()
    del raw["profile_assignments"]

    with pytest.raises(ValueError, match="explicitly define profile assignments"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_requires_explicit_selection_strategy():
    raw = _valid_raw_config()
    del raw["selection_strategy"]

    with pytest.raises(ValueError, match="selection_strategy must be declared"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_validation_selection_requires_split_and_seeds():
    raw = _valid_raw_config()
    raw["selection_strategy"] = "validation"

    with pytest.raises(ValueError, match="validation_fraction > 0"):
        _populate_dataclass(IPPOTrainingConfig, raw)

    raw["validation_fraction"] = 0.25
    with pytest.raises(ValueError, match="validation_seeds"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_validation_selection_accepts_multiple_unique_seeds():
    raw = _valid_raw_config()
    raw.update(
        selection_strategy="validation",
        validation_fraction=0.25,
        validation_seeds=(3, 7, 11),
    )

    config = _populate_dataclass(IPPOTrainingConfig, raw)

    assert config.validation_seeds == (3, 7, 11)


@pytest.mark.parametrize("validation_seeds", [(3, 3), [3, 7], (-1,)])
def test_validation_selection_rejects_invalid_seeds(validation_seeds):
    raw = _valid_raw_config()
    raw.update(
        selection_strategy="validation",
        validation_fraction=0.25,
        validation_seeds=validation_seeds,
    )

    with pytest.raises((TypeError, ValueError), match="validation_seeds"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_final_selection_rejects_reserved_validation_data():
    raw = _valid_raw_config()
    raw["validation_fraction"] = 0.25

    with pytest.raises(ValueError, match="requires config.validation_fraction=0"):
        _populate_dataclass(IPPOTrainingConfig, raw)


def test_populate_dataclass_rejects_non_dict_profile_data():
    raw = _valid_raw_config()
    raw["profile_assignments"] = []

    with pytest.raises(ValueError, match="explicitly define profile assignments"):
        _populate_dataclass(IPPOTrainingConfig, raw)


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


def test_populate_dataclass_rejects_removed_environment_type_alias():
    raw = _valid_raw_config()
    raw["environment_type"] = raw.pop("environment")

    with pytest.raises(ValueError, match="Unknown config fields.*environment_type"):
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

def test_load_config_dispatches_to_primal_dual_ippo(tmp_path):
    cfg = _write_config_dict(
        tmp_path,
        _valid_raw_config(PRDL_IPPO_DEFINITION),
    )
    assert isinstance(load_config(str(cfg)), PrimalDualTrainingConfig)


def test_load_config_dispatches_to_ippo(tmp_path):
    cfg = _write_config_dict(tmp_path, _valid_raw_config())
    config = load_config(str(cfg))
    assert isinstance(config, IPPOTrainingConfig)
    assert config.config_source_path == str(cfg.resolve())


def test_load_config_selects_one_project_local_algorithm_entry(tmp_path):
    algorithm_module = tmp_path / "project_algorithm.py"
    algorithm_module.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass

            from sageflex.algorithms import (
                AlgorithmDefinition,
                BaseTrainingConfig,
            )

            ALGORITHM_NAME = "project_actor_critic"

            @dataclass(frozen=True)
            class ProjectConfig(BaseTrainingConfig):
                total_updates: int = 1
                steps_per_environment_per_update: int = 4

            def build(config, env):
                raise NotImplementedError

            def load_policy(artifact, metadata):
                raise NotImplementedError

            def decode_policy_config(type_name, fields):
                raise NotImplementedError

            DEFINITION = AlgorithmDefinition(
                name=ALGORITHM_NAME,
                config_class=ProjectConfig,
                build_learner=build,
                load_policy=load_policy,
                decode_policy_config=decode_policy_config,
                constraint_mode="soft",
            )
            """
        ),
        encoding="utf-8",
    )
    raw = _valid_raw_config()
    raw.pop("algorithm")
    raw.pop("steps_per_environment_per_update", None)
    raw.pop("environment")
    config_path = _write_config(
        tmp_path,
        "from project_algorithm import DEFINITION\n"
        "from sageflex.envs import HEMS\n\n"
        f"config = {raw!r}\n"
        "config['algorithm'] = DEFINITION\n"
        "config['environment'] = HEMS\n",
    )

    config = load_config(str(config_path))

    assert type(config).__name__ == "ProjectConfig"
    assert config.algorithm.name == "project_actor_critic"
    assert config.algorithm_name == "project_actor_critic"
    assert "project_algorithm" not in sys.modules


def test_source_path_is_loader_owned_and_not_a_config_field(tmp_path):
    raw = _valid_raw_config()
    raw["config_source_path"] = "/tmp/injected.py"
    cfg = _write_config_dict(tmp_path, raw)

    with pytest.raises(ValueError, match="Unknown config fields.*config_source_path"):
        load_config(str(cfg))


def test_load_config_rejects_string_algorithm_names(tmp_path):
    raw = _valid_raw_config()
    raw.pop("algorithm")
    raw.pop("environment")
    cfg = _write_config(
        tmp_path,
        "from sageflex.envs import HEMS\n\n"
        f"config = {raw!r}\n"
        "config['algorithm'] = 'ippo'\n"
        "config['environment'] = HEMS\n",
    )
    with pytest.raises(TypeError, match="AlgorithmDefinition"):
        load_config(str(cfg))
