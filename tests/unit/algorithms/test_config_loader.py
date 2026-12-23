import textwrap
from pathlib import Path
import os
import py_compile
import sys
from types import ModuleType

import jax
import jax.numpy as jnp
import pytest

from sageflex.algorithm_tools.configuration import (
    _load_config_source,
    _build_config,
    config_source,
    load_config,
    snapshot_config,
)
from sageflex.algorithms.ippo import (
    IPPO,
    PRDL_IPPO,
    PrimalDualTrainingConfig,
    TrainingConfig as IPPOTrainingConfig,
)
from sageflex.algorithms.primal_dual import resolve_constraint_schedule, reward_penalties
from sageflex.envs import HEMS
from sageflex.algorithm_tools.provenance import resolved_config_document


def _write_config(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "cfg.py"
    p.write_text(textwrap.dedent(body))
    return p


def _valid_raw_config(algorithm=IPPO) -> dict:
    config = {
        "data_path": "test",
        "hidden_dims": (16, 16),
        "algorithm": algorithm,
        "environment": HEMS,
        "selection_strategy": "final",
        "agent_configs": [
            {
                "agent_name": "home_0",
                "devices": [
                    {"type": "battery", "device_name": "battery_main"},
                    {
                        "type": "demand",
                        "device_name": "demand_main",
                        "peak_power_kW": 4.0,
                    },
                    {
                        "type": "solar",
                        "device_name": "solar_main",
                        "peak_power_kW": 3.0,
                    },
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


def test_selection_defaults_and_primal_dual_validation():
    standard = _build_config(_valid_raw_config())
    assert not standard.primal_dual
    assert standard.selection_criterion == "reward"

    raw = _valid_raw_config(PRDL_IPPO)
    raw.pop("selection_strategy")
    tolerance = raw.pop("feasibility_tolerance")
    config = _build_config(raw)
    assert config.primal_dual
    assert config.selection_strategy == "final"
    assert config.selection_criterion == "constraint"

    config.selection_strategy = "validation"
    config.validation_fraction = 0.25
    config.validation_seeds = (3, 7)
    with pytest.raises(ValueError, match="feasibility_tolerance"):
        snapshot_config(config)
    config.feasibility_tolerance = tolerance
    assert snapshot_config(config).selection_criterion == "constraint"
    config.selection_criterion = "reward"
    with pytest.raises(ValueError, match="selection_criterion"):
        snapshot_config(config)


def test_constraint_selection_preserves_fixed_penalties_in_saved_config(tmp_path):
    config = _build_config(_valid_raw_config())
    config.selection_strategy = "validation"
    config.validation_seeds = (3, 7)
    config.validation_fraction = 0.25
    config.constraint_penalties = {"voltage": 4.0}
    reward = snapshot_config(config)
    config.selection_criterion = "constraint"
    config.feasibility_tolerance = 1e-3
    selected = snapshot_config(config)
    source = config_source(selected, resolved_config_document(selected))
    restored = load_config(_write_config(tmp_path, source))

    assert reward.selection_criterion == "reward"
    assert restored.selection_criterion == "constraint"
    assert restored.feasibility_tolerance == 1e-3
    for settings in (reward, selected, restored):
        schedule = resolve_constraint_schedule(settings, ("voltage",))
        assert not schedule.primal_dual
        assert reward_penalties(schedule, jnp.array([9.0])).tolist() == [4.0]


def test_user_config_cannot_override_algorithm_constraint_handling():
    raw = _valid_raw_config()
    raw["primal_dual"] = True
    with pytest.raises(TypeError, match="primal_dual"):
        _build_config(raw)


def test_relative_data_paths_stay_inside_project_data(tmp_path):
    from sageflex.data.profile_manifest import resolve_config_data_path

    raw = _valid_raw_config()
    raw["data_path"] = tmp_path
    config = _build_config(raw)
    assert resolve_config_data_path(config.data_path, config_path=None) == tmp_path.resolve()
    for invalid in ("data", "../hems", "data/../hems"):
        raw = _valid_raw_config()
        raw["data_path"] = invalid
        with pytest.raises((TypeError, ValueError), match="data_path"):
            _build_config(raw)


def test_inherited_example_configs_honor_their_explicit_data_path(tmp_path):
    import shutil

    source = Path(__file__).resolve().parents[2] / "configs/hems"
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'config-test'\n")
    copies = tmp_path / "tests/configs/hems"
    shutil.copytree(source, copies)
    (tmp_path / "tests/__init__.py").touch()
    (tmp_path / "tests/configs/__init__.py").touch()
    for name in (
        "ippo_500",
        "mappo_500",
        "mappo_smoke",
        "qmix_smoke",
        "prdl_ippo_500",
        "prdl_mappo_500",
        "prdl_mappo_smoke",
        "prdl_qmix",
        "prdl_qmix_smoke",
    ):
        config_path = copies / f"{name}.py"
        config_path.write_text(
            config_path.read_text().replace(
                '"data_path": "hems"',
                '"data_path": "research-data"',
                1,
            )
        )
        assert load_config(str(config_path)).data_path == "research-data", name


def _write_config_dict(tmp_path: Path, config: dict) -> Path:
    serializable = dict(config)
    environment_class = serializable.pop("environment", None)
    if environment_class is not HEMS:
        raise ValueError("This config fixture supports only the built-in HEMS class.")
    algorithm = serializable.pop("algorithm")
    definitions = {
        "ippo": "IPPO",
        "prdl-ippo": "PRDL_IPPO",
    }
    definition_name = definitions.get(getattr(algorithm, "name", None))
    if definition_name is None:
        raise ValueError("This fixture supports the two built-in IPPO definitions.")
    return _write_config(
        tmp_path,
        "from sageflex.algorithms.ippo import (\n"
        "    IPPO, PRDL_IPPO,\n"
        ")\n"
        "from sageflex.envs import HEMS\n\n"
        f"config = {serializable!r}\n"
        f"config['algorithm'] = {definition_name}\n"
        "config['environment'] = HEMS\n",
    )


# ==============================================================================
# _load_config_source
# ==============================================================================


def test_load_config_source_returns_config_dict(tmp_path):
    cfg = _write_config(
        tmp_path,
        """
        from sageflex.algorithms.ippo import IPPO

        config = {"algorithm": IPPO, "seed": 7}
    """,
    )
    raw = _load_config_source(str(cfg))[0]
    assert raw["algorithm"] is IPPO
    assert raw["seed"] == 7


def test_load_config_can_import_a_sibling_named_cfg(tmp_path, monkeypatch):
    config_source = _write_config_dict(tmp_path, _valid_raw_config()).read_text()
    (tmp_path / "cfg.py").write_text("HIDDEN_DIMS = (8, 8)\n")
    experiment = tmp_path / "experiment.py"
    experiment.write_text(
        config_source + "\nfrom cfg import HIDDEN_DIMS\n"
        "class ResearchHEMS(HEMS):\n"
        "    @staticmethod\n"
        "    def hidden_dims():\n"
        "        from cfg import HIDDEN_DIMS\n"
        "        return HIDDEN_DIMS\n"
        "config['hidden_dims'] = HIDDEN_DIMS\n"
        "config['environment'] = ResearchHEMS\n"
    )
    foreign = ModuleType("cfg")
    foreign.HIDDEN_DIMS = 100
    monkeypatch.setitem(sys.modules, "cfg", foreign)

    config = load_config(experiment)

    assert config.hidden_dims == config.environment.hidden_dims() == (8, 8)
    assert sys.modules["cfg"] is foreign


def test_load_config_ignores_stale_bytecode_for_config_and_sibling(tmp_path):
    raw = _valid_raw_config()
    raw["learning_rate"] = 0.001
    config_path = _write_config_dict(tmp_path, raw)
    config_path.write_text(
        config_path.read_text() + "\nfrom hyperparameters import HIDDEN_DIMS\n"
        "config['hidden_dims'] = HIDDEN_DIMS\n",
    )
    parameters_path = tmp_path / "hyperparameters.py"
    parameters_path.write_text("HIDDEN_DIMS = (8, 8)\n")
    for path, old, new in (
        (config_path, "0.001", "0.002"),
        (parameters_path, "8", "9"),
    ):
        source = path.read_text()
        # Timestamp pycs compare only whole seconds and source length.
        os.utime(path, (1_700_000_000.1, 1_700_000_000.1))
        py_compile.compile(
            str(path),
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        )
        path.write_text(source.replace(old, new))
        os.utime(path, (1_700_000_000.9, 1_700_000_000.9))

    config = load_config(config_path)
    assert config.learning_rate == 0.002
    assert config.hidden_dims == (9, 9)


def test_load_config_selects_one_config_local_environment_file(tmp_path, monkeypatch):
    """Deferred imports retain their project, including while JAX traces a hook."""
    previous_package = ModuleType("local_components")
    foreign_component = ModuleType("local_components.foreign_only")
    foreign_component.power = 100.0
    monkeypatch.setitem(sys.modules, "local_components", previous_package)
    monkeypatch.setitem(sys.modules, "local_components.foreign_only", foreign_component)
    previous_path = sys.path[:]
    previous_finders = sys.meta_path[:]
    raw = _valid_raw_config()
    raw.pop("environment")
    raw.pop("algorithm")
    configurations = []
    for name, rating in (("first", 2.0), ("second", 5.0)):
        project = tmp_path / name
        components = project / "local_components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("from . import network\n")
        (components / "network.py").write_text(
            textwrap.dedent(f"""
            from __future__ import annotations
            from dataclasses import dataclass
            from . import limits

            @dataclass(frozen=True)
            class Rating:
                power: float = {rating}

            def response(command):
                return command * limits.power()
            """)
        )
        # The package cycle must use Python's existing in-progress module.
        (components / "limits.py").write_text(
            "from . import network\ndef power():\n    return network.Rating().power\n"
        )
        (components / "broken.py").write_text(
            "from . import broken_dependency\n"
            "raise RuntimeError('deliberate component import failure')\n"
        )
        (components / "broken_dependency.py").write_text("from . import broken\n")
        (project / "my_environment.py").write_text(
            textwrap.dedent("""
            from sageflex.envs import HEMS

            class MyEnvironment(HEMS):
                @staticmethod
                def response(command):
                    import local_components.network
                    return local_components.network.response(command)

                @staticmethod
                def broken_component():
                    from local_components import broken
                    return broken

                @staticmethod
                def missing_component():
                    from local_components import foreign_only
                    return foreign_only.power
            """)
        )
        config_path = _write_config(
            project,
            f"""
            from sageflex.algorithms.ippo import IPPO
            from my_environment import MyEnvironment

            config = {raw!r}
            config["algorithm"] = IPPO
            config["environment"] = MyEnvironment
            """,
        )
        configurations.append(load_config(config_path))

    # Both objects remain usable after loading another same-named project.
    for config, rating in zip(configurations, (2.0, 5.0), strict=True):
        # The package's first import happens during tracing, not an eager warm-up.
        compiled = jax.jit(config.environment.response)
        assert float(compiled(jnp.float32(4.0))) == 4.0 * rating
        assert config.environment.response(3.0) == 3.0 * rating
        assert resolved_config_document(config)["environment"] == {
            "callable": "my_environment:MyEnvironment"
        }
        for _ in range(2):
            with pytest.raises(
                RuntimeError, match="deliberate component import failure"
            ):
                config.environment.broken_component()
        with pytest.raises(ImportError, match="foreign_only"):
            config.environment.missing_component()
        assert sys.modules["local_components"] is previous_package
        assert sys.modules["local_components.foreign_only"] is foreign_component
        assert "my_environment" not in sys.modules
        assert "local_components.network" not in sys.modules
        assert sys.path == previous_path
        assert sys.meta_path == previous_finders

    assert configurations[0].environment.response(1.0) == 2.0


def test_load_config_source_nonexistent_path_raises(tmp_path):
    with pytest.raises((ImportError, Exception)):
        _load_config_source(str(tmp_path / "does_not_exist.py"))[0]


# ==============================================================================
# _build_config
# ==============================================================================


def test_build_config_sets_fields_without_rewriting_algorithm():
    raw = _valid_raw_config(PRDL_IPPO)
    raw["seed"] = 99
    raw["hours"] = 24
    raw["dt"] = 0.25
    raw["steps_per_environment_per_update"] = 96
    raw["num_parallel_envs"] = 7
    config = _build_config(raw)

    assert config.algorithm is PRDL_IPPO
    assert config.algorithm_name == "prdl-ippo"
    assert config.seed == 99
    assert config.episode_length == 96
    assert config.num_parallel_envs == 7
    assert config.profile_assignments == raw["profile_assignments"]


def test_build_config_derives_episode_length_from_required_hours_and_dt():
    raw = _valid_raw_config()
    config = _build_config(raw)

    assert config.hours == 1.0
    assert config.dt == 0.25
    assert config.episode_length == 4
    assert resolved_config_document(config)["episode_length"] == 4

    raw["episode_length"] = 4
    with pytest.raises(TypeError, match="episode_length"):
        _build_config(raw)


def test_validation_selection_accepts_multiple_unique_seeds():
    raw = _valid_raw_config()
    raw.update(
        selection_strategy="validation",
        validation_fraction=0.25,
        validation_seeds=(3, 7, 11),
    )

    config = _build_config(raw)

    assert config.validation_seeds == (3, 7, 11)


def test_build_config_counts_agents_from_agent_configs():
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
    config = _build_config(raw)

    assert config.num_agents == 3


def test_build_config_rejects_removed_environment_type_alias():
    raw = _valid_raw_config()
    raw["environment_type"] = raw.pop("environment")

    with pytest.raises(TypeError, match="environment_type"):
        _build_config(raw)


def test_enabled_tracking_accepts_an_explicit_entity():
    raw = _valid_raw_config()
    raw["tracking_mode"] = "offline"
    raw["tracking_entity"] = "research-group"

    config = _build_config(raw)

    assert config.tracking_entity == "research-group"


# ==============================================================================
# load_config
# ==============================================================================


def test_load_config_dispatches_to_primal_dual_ippo(tmp_path):
    cfg = _write_config_dict(
        tmp_path,
        _valid_raw_config(PRDL_IPPO),
    )
    assert isinstance(load_config(str(cfg)), PrimalDualTrainingConfig)


def test_load_config_dispatches_to_ippo(tmp_path):
    cfg = _write_config_dict(tmp_path, _valid_raw_config())
    config = load_config(str(cfg))
    assert isinstance(config, IPPOTrainingConfig)
    assert config.config_source_path == str(cfg.resolve())


def test_load_config_selects_one_project_local_algorithm_entry(
    tmp_path, verified_profile_data
):
    from dataclasses import asdict

    from sageflex.algorithms.api import build_environment_metadata
    from sageflex.data.providers import GrainEpisodeProvider
    from sageflex.data.assignments import build_profile_requirements
    from sageflex.api import build_environment

    (tmp_path / "algorithm_defaults.py").write_text("TRAINING_UPDATES = 3\n")
    (tmp_path / "algorithm_implementation.py").write_text(
        textwrap.dedent("""
        from dataclasses import replace
        from sageflex.algorithms.ippo import IPPO

        def build(config, env):
            return IPPO.build_learner(config, env)

        def load_policy(artifact, metadata):
            return IPPO.load_policy(replace(artifact, algorithm="ippo"), metadata)

        def decode_policy_config(type_name, fields):
            return IPPO.decode_policy_config(type_name, fields)
        """)
    )
    algorithm_module = tmp_path / "project_algorithm.py"
    algorithm_module.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from dataclasses import dataclass

            from sageflex.algorithms import AlgorithmDefinition
            from sageflex.algorithms.ippo import TrainingConfig, learn

            ALGORITHM_NAME = "project_actor_critic"

            @dataclass
            class ProjectConfig(TrainingConfig):
                def __post_init__(self):
                    super().__post_init__()
                    from algorithm_defaults import TRAINING_UPDATES
                    self.training_updates = TRAINING_UPDATES

            def build(config, env):
                from algorithm_implementation import build
                return build(config, env)

            def load_policy(artifact, metadata):
                from algorithm_implementation import load_policy
                return load_policy(artifact, metadata)

            def decode_policy_config(type_name, fields):
                from algorithm_implementation import decode_policy_config
                return decode_policy_config(type_name, fields)

            DEFINITION = AlgorithmDefinition(
                name=ALGORITHM_NAME,
                config_class=ProjectConfig,
                learn=learn,
                build_learner=build,
                load_policy=load_policy,
                decode_policy_config=decode_policy_config,
                primal_dual=False,
            )
            """
        ),
        encoding="utf-8",
    )
    raw = _valid_raw_config()
    raw.pop("algorithm")
    raw.pop("environment")
    raw["hidden_dims"] = (4, 4)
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
    assert config.training_updates == 3
    with GrainEpisodeProvider(
        agent_configs=config.agent_configs,
        profile_requirements=build_profile_requirements(config.agent_configs),
        profile_assignments={
            "path": verified_profile_data,
            **config.profile_assignments,
        },
        episode_length=config.episode_length,
        num_parallel_envs=1,
        test_fraction=0.0,
    ) as provider:
        env = build_environment(config, data_split="train", episode_provider=provider)
        learner = config.algorithm.build_learner(config, env)
        state = learner.initialize(jax.random.key(0))
        metadata = build_environment_metadata(env)
        artifact = learner.export_policy(state, metadata)
        policy_config = artifact.policy_config
        decoded = config.algorithm.decode_policy_config(
            f"{type(policy_config).__module__}:{type(policy_config).__qualname__}",
            asdict(policy_config),
        )
        assert decoded == policy_config
        loaded = config.algorithm.load_policy(artifact, metadata)
        _, time_step = env.reset(
            jax.random.key(1),
            provider.get_episode(split="train", index=0).step(0),
        )
        original_actions, _, _ = learner.build_policy(state).act(
            (),
            time_step,
            jax.random.key(2),
            deterministic=True,
        )
        loaded_actions, _, _ = loaded.act(
            (),
            time_step,
            jax.random.key(2),
            deterministic=True,
        )
        assert jnp.array_equal(loaded_actions["home_0"], original_actions["home_0"])
    assert "project_algorithm" not in sys.modules
    assert "algorithm_defaults" not in sys.modules
    assert "algorithm_implementation" not in sys.modules


def test_source_path_is_loader_owned_and_not_a_config_field(tmp_path):
    raw = _valid_raw_config()
    raw["config_source_path"] = "/tmp/injected.py"
    cfg = _write_config_dict(tmp_path, raw)

    with pytest.raises(TypeError, match="config_source_path"):
        load_config(str(cfg))
