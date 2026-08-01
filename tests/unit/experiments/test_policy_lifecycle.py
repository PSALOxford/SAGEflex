"""Tests for the algorithm-independent Phase 4 experiment lifecycle."""

from types import SimpleNamespace

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import (
    ArtifactLabels,
    Learner,
    PolicyInfo,
    TrainMetrics,
)
from sageflex.experiments import evaluation, training


@struct.dataclass
class _ToyState:
    value: jax.Array  # float32 scalar


class _ToyProvider:
    def set_split(self, split: str) -> None:
        assert split == "train"

    def __iter__(self):
        return self

    def __next__(self):
        return {"value": jnp.asarray(1.0, dtype=jnp.float32)}


def test_common_training_loop_accepts_a_toy_learner() -> None:
    def init(key: jax.Array) -> _ToyState:
        del key
        return _ToyState(value=jnp.asarray(0.0, dtype=jnp.float32))

    @jax.jit
    def learn_chunk(
        state: _ToyState,
        episode_batch: dict[str, jax.Array],
    ) -> tuple[_ToyState, TrainMetrics]:
        next_value = state.value + episode_batch["value"]
        return (
            state.replace(value=next_value),
            TrainMetrics(values=next_value[None]),
        )

    policy = object()
    learner = Learner(
        num_updates=2,
        episode_steps_per_update=1,
        print_every=1,
        metric_names=("value",),
        init=init,
        learn_chunk=learn_chunk,
        make_policy=lambda state: policy,
        export_policy=lambda state, metadata: None,
    )

    result = training._train(learner, _ToyProvider(), seed=0)

    assert float(result.learner_state.value) == 2.0
    np.testing.assert_array_equal(result.history["value"], [1.0, 2.0])
    assert result.policy is policy


class _SavedPolicy:
    info_names = ()

    def initial_state(self, batch_shape):
        assert batch_shape == ()
        return ()

    def prepare_episode(self, policy_state, context):
        del context
        return policy_state

    def reset(self, policy_state, episode_start):
        del episode_start
        return policy_state

    def act(self, policy_state, time_step, key, *, deterministic):
        del time_step, key, deterministic
        return {}, policy_state, PolicyInfo(
            values=jnp.empty((0, 0), dtype=jnp.float32)
        )


class _EvaluationProvider:
    assignment_summary = "test profiles"
    profile_cache_hit = True
    data_storage = "memory"
    compact_bytes = 4
    episode_batch_bytes = 4
    profile_cache_path = "cache"

    def __init__(self):
        self.closed = False

    def set_split(self, split: str) -> None:
        assert split == "test"

    def get_split_episode_count(self, split: str) -> int:
        assert split == "test"
        return 1

    def close(self) -> None:
        self.closed = True


def test_saved_evaluation_loads_policy_without_building_learner(
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "policy.msgpack"
    model_path.write_bytes(b"saved-policy")
    provider = _EvaluationProvider()
    policy = _SavedPolicy()
    loaded = []

    def load_policy(artifact, metadata):
        loaded.append((artifact, metadata))
        return policy

    entry = SimpleNamespace(
        name="toy",
        build=lambda config, env: (_ for _ in ()).throw(
            AssertionError("evaluation must not build a learner")
        ),
        policy_config=lambda config: ("toy-policy",),
        artifact_labels=lambda config: ArtifactLabels({}),
        load_policy=load_policy,
    )
    env = SimpleNamespace(
        global_constraint_names=(),
        num_agents=11,
    )
    config = SimpleNamespace(
        algorithm="toy",
        env_name="hems",
        network_name="hems",
        num_agents=11,
        env_kwargs={},
        agent_configs=[],
        profile_data={"path": "unused"},
        episode_length=1,
        test_prop=0.2,
        validation_prop=0.0,
        seed=1,
        data_storage="memory",
        algorithm_dir="toy",
        action_type="continuous",
    )

    monkeypatch.setattr(evaluation, "get_algorithm", lambda name: entry)
    monkeypatch.setattr(
        evaluation,
        "build_episode_provider",
        lambda **kwargs: provider,
    )
    monkeypatch.setattr(
        evaluation,
        "build_profile_requirements",
        lambda *args: (),
    )
    monkeypatch.setattr(evaluation, "make_env", lambda config, mode: env)
    monkeypatch.setattr(evaluation, "build_env_metadata", lambda env: "metadata")
    monkeypatch.setattr(evaluation, "OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(
        evaluation,
        "run_independent_evaluation",
        lambda **kwargs: {
            "summary_metrics": {
                "end_state_violation_frequency": 0.0,
                "end_state_violation_magnitude": 0.0,
                "mean_daily_cost": 1.0,
            }
        },
    )

    evaluation.run_evaluation(config, model_path=str(model_path))

    assert len(loaded) == 1
    artifact, metadata = loaded[0]
    assert artifact.payload == b"saved-policy"
    assert artifact.policy_config == ("toy-policy",)
    assert metadata == "metadata"
    assert provider.closed
