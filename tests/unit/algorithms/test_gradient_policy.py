"""End-to-end checks for the GradMA and GradMAP public learner boundary."""

from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.api import build_environment_metadata
from sageflex.algorithms.gradma import (
    GRADMA_DEFINITION,
    PRDL_GRADMA_DEFINITION,
    PrimalDualTrainingConfig as PrimalDualGradMAConfig,
    TrainingConfig as GradMAConfig,
)
from sageflex.algorithms.gradmap import (
    GRADMAP_DEFINITION,
    PRDL_GRADMAP_DEFINITION,
    PrimalDualTrainingConfig as PrimalDualGradMAPConfig,
    TrainingConfig as GradMAPConfig,
)
from sageflex.algorithms.tools.rollout import slice_episode_step
from sageflex.envs import DistNetEnv, HEMS
from sageflex.envs.distnet_env import EnvironmentParameters
from envs.test_distnet_env import _provider_for


def _agent_configs() -> list[dict]:
    return [
        {
            "agent_name": "battery_agent",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 10.0,
                    "max_power": 5.0,
                    "end_soc_target": 5.0,
                    "use_nonlinear_efficiency": False,
                    "device_safe_clipping": True,
                }
            ],
        },
        {
            "agent_name": "generator_agent",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "generator_main",
                    "p_min": 0.0,
                    "p_max": 5.0,
                    "ramp_up": 0.5,
                    "ramp_down": 0.5,
                    "device_safe_clipping": True,
                }
            ],
        },
    ]


@pytest.mark.parametrize(
    ("algorithm_definition", "config_factory"),
    (
        (GRADMA_DEFINITION, GradMAConfig),
        (PRDL_GRADMA_DEFINITION, PrimalDualGradMAConfig),
        (GRADMAP_DEFINITION, GradMAPConfig),
        (PRDL_GRADMAP_DEFINITION, PrimalDualGradMAPConfig),
    ),
)
def test_gradient_policy_updates_and_reloads_on_distnet(
    algorithm_definition,
    config_factory: Callable,
) -> None:
    """Protect one real action-gradient update and the common policy artifact."""
    agent_configs = _agent_configs()
    provider = _provider_for(
        agent_configs,
        episode_length=4,
        num_parallel_envs=2,
    )
    environment = DistNetEnv(
        agent_configs=agent_configs,
        hours=4,
        dt=1.0,
        episode_provider=provider,
        environment_parameters=EnvironmentParameters(
            distribution_derivative="implicit",
            capacity_scale=1.0,
        ),
    )
    algorithm_options = (
        {"proximal_updates": 2}
        if algorithm_definition.name.endswith("gradmap")
        else {}
    )
    constraint_options = (
        {
            "dual_updates": 1,
            "policy_updates_per_dual_update": 1,
            "dual_learning_rates": {"voltage": 1.0},
        }
        if algorithm_definition.name.startswith("prdl-")
        else {
            "training_updates": 1,
            "constraint_penalties": {"voltage": 1.0},
        }
    )
    config = config_factory(
        algorithm=algorithm_definition,
        environment=DistNetEnv,
        network_name="ieee13",
        action_type="continuous",
        num_parallel_envs=2,
        hours=4,
        dt=1.0,
        steps_per_environment_per_update=4,
        agent_configs=agent_configs,
        profile_assignments={},
        **constraint_options,
        **algorithm_options,
    )
    learner = algorithm_definition.build_learner(config, environment)
    has_dual_metrics = any(name.startswith("lam_") for name in learner.metric_names)
    assert has_dual_metrics == algorithm_definition.name.startswith("prdl-")
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    updated_state, metrics = learner.update(learner_state, next(provider))
    metrics_by_name = dict(
        zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True)
    )

    assert int(updated_state.update_count) == 1
    assert np.all(np.isfinite(metrics.metric_values))
    assert metrics_by_name["environment_gradient_norm"] > 0.0
    assert metrics_by_name["invalid_environment_gradient_fraction"] == 0.0

    metadata = build_environment_metadata(environment)
    artifact = learner.export_policy(updated_state, metadata)
    assert artifact.algorithm == algorithm_definition.name
    policy = algorithm_definition.load_policy(artifact, metadata)
    reset_keys = jax.random.split(jax.random.PRNGKey(1), 2)
    initial_episode_steps = slice_episode_step(next(provider), 0)
    _, initial_time_steps = jax.vmap(environment.reset)(
        reset_keys,
        initial_episode_steps,
    )
    actions, _, diagnostics = policy.act(
        policy.initial_state((2,)),
        initial_time_steps,
        jax.random.PRNGKey(2),
        deterministic=True,
    )

    assert tuple(actions) == tuple(environment.agents)
    assert all(action.shape == (2, 1) for action in actions.values())
    assert all(action.dtype == jnp.float32 for action in actions.values())
    assert diagnostics.agent_diagnostics.shape == (2, 2, 2)


@pytest.mark.parametrize(
    ("algorithm_definition", "config_factory"),
    ((GRADMA_DEFINITION, GradMAConfig), (GRADMAP_DEFINITION, GradMAPConfig)),
)
def test_gradient_policy_excludes_forward_power_flow_failures(
    algorithm_definition, config_factory,
) -> None:
    """A failed fixed point is not a usable environment gradient."""
    agent_configs = [
        {
            "agent_name": "generator_agent",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "generator_main",
                    "p_min": 0.0,
                    "p_max": 100_000.0,
                    "ramp_up": 100_000.0,
                    "ramp_down": 100_000.0,
                    "device_safe_clipping": True,
                }
            ],
        }
    ]
    provider = _provider_for(
        agent_configs,
        episode_length=2,
        num_parallel_envs=2,
    )
    environment = DistNetEnv(
        agent_configs=agent_configs,
        hours=2,
        dt=1.0,
        episode_provider=provider,
        environment_parameters=EnvironmentParameters(
            distribution_derivative="implicit",
            capacity_scale=1.0,
        ),
    )
    config = config_factory(
        algorithm=algorithm_definition,
        environment=DistNetEnv,
        network_name="ieee13",
        action_type="continuous",
        num_parallel_envs=2,
        hours=2,
        dt=1.0,
        steps_per_environment_per_update=2,
        training_updates=1,
        constraint_penalties={"voltage": 1.0},
        agent_configs=agent_configs,
        profile_assignments={},
    )
    with pytest.raises(ValueError, match="network_failure"):
        algorithm_definition.build_learner(
            replace(
                config,
                constraint_penalties={"network_failure": 1.0},
            ),
            environment,
        )
    learner = algorithm_definition.build_learner(config, environment)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    updated_state, metrics = learner.update(learner_state, next(provider))
    metrics_by_name = dict(
        zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True)
    )

    assert "vio_network_failure" not in metrics_by_name
    assert metrics_by_name["invalid_environment_gradient_fraction"] == 1.0
    assert metrics_by_name["environment_gradient_norm"] == 0.0
    assert metrics_by_name["policy_std_mean"] == pytest.approx(np.exp(config.initial_log_std))
    assert metrics_by_name["entropy"] == pytest.approx(
        config.initial_log_std + 0.5 * np.log(2.0 * np.pi * np.e)
    )
    for initial, updated in zip(
        jax.tree.leaves(learner_state.params), jax.tree.leaves(updated_state.params), strict=True,
    ):
        np.testing.assert_array_equal(initial, updated)


def test_gradma_reads_solver_status_without_a_named_voltage_constraint() -> None:
    """HEMS gradients use the network result, not a constraint-name convention."""
    agent_configs = _agent_configs()
    provider = _provider_for(
        agent_configs,
        episode_length=2,
        num_parallel_envs=2,
        network_requirements=(),
    )
    environment = HEMS(
        agent_configs=agent_configs,
        hours=2,
        dt=1.0,
        episode_provider=provider,
    )
    config = GradMAConfig(
        algorithm=GRADMA_DEFINITION,
        environment=HEMS,
        network_name="hems",
        action_type="continuous",
        num_parallel_envs=2,
        hours=2,
        dt=1.0,
        steps_per_environment_per_update=2,
        training_updates=1,
        constraint_penalties={"substation": 1.0},
        agent_configs=agent_configs,
        profile_assignments={},
    )
    learner = GRADMA_DEFINITION.build_learner(config, environment)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    _, metrics = learner.update(learner_state, next(provider))
    metrics_by_name = dict(
        zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True)
    )

    assert metrics_by_name["invalid_environment_gradient_fraction"] == 0.0


class _EarlyTerminatingHEMS(HEMS):
    """Each scenario has one or two valid task steps inside a four-row profile."""

    finite_after_termination = False

    def _remaining_task_steps(self, state):
        stop_after = jnp.where(
            state.profile_values["agent"]["import_price"][0] < 0.3,
            1,
            2,
        )
        return (stop_after - state.t).astype(jnp.float32)

    def termination(
        self, previous_state, next_state, rewards, costs, constraints, network_output,
    ):
        del previous_state, rewards, costs, constraints, network_output
        return self._remaining_task_steps(next_state) <= 0

    def rewards(
        self, previous_state, actions, device_step, agent_metrics,
        network_output, next_state, costs, constraints,
    ):
        rewards = super().rewards(
            previous_state, actions, device_step, agent_metrics,
            network_output, next_state, costs, constraints,
        )
        remaining = self._remaining_task_steps(previous_state)
        if self.finite_after_termination:
            remaining = jnp.maximum(remaining, 1.0)
        # Both variants are identical on every valid task transition. Only
        # calls after termination encounter the undefined denominator.
        return {agent: reward / remaining for agent, reward in rewards.items()}


class _FiniteAfterTerminationHEMS(_EarlyTerminatingHEMS):
    finite_after_termination = True


@pytest.mark.parametrize(
    ("algorithm_definition", "config_factory"),
    ((GRADMA_DEFINITION, GradMAConfig), (GRADMAP_DEFINITION, GradMAPConfig)),
)
def test_gradient_policy_skips_post_terminal_derivatives(
    algorithm_definition, config_factory,
) -> None:
    """Mixed early endings must not poison the preceding, valid action gradients."""
    agents = [{
        "agent_name": "home",
        "devices": [{"type": "gen", "device_name": "generator"}],
    }]
    provider = _provider_for(
        agents, episode_length=4, num_parallel_envs=2, network_requirements=(),
    )
    episode_batch = next(provider)
    episode_batch["agent"]["import_price"] = (
        episode_batch["agent"]["import_price"].at[1].set(0.4)
    )
    updated_states = []
    metrics_by_environment = []
    for environment_class in (_FiniteAfterTerminationHEMS, _EarlyTerminatingHEMS):
        environment = environment_class(
            agent_configs=agents, hours=4, dt=1, episode_provider=provider,
        )
        options = (
            {"proximal_updates": 2}
            if algorithm_definition is GRADMAP_DEFINITION
            else {}
        )
        config = config_factory(
            algorithm=algorithm_definition, environment=environment_class,
            agent_configs=agents, hours=4, dt=1, num_parallel_envs=2,
            steps_per_environment_per_update=4, training_updates=1,
            hidden_dim=4, **options,
        )
        learner = algorithm_definition.build_learner(config, environment)
        initial = learner.initialize(jax.random.key(7))
        updated, metrics = learner.update(initial, episode_batch)
        named_metrics = dict(zip(
            learner.metric_names, np.asarray(metrics.metric_values), strict=True,
        ))
        assert np.all(np.isfinite(metrics.metric_values))
        assert named_metrics["invalid_environment_gradient_fraction"] == 0.0
        assert named_metrics["environment_gradient_norm"] > 0.0
        updated_states.append(updated)
        metrics_by_environment.append(metrics.metric_values)

    np.testing.assert_allclose(
        metrics_by_environment[0], metrics_by_environment[1], rtol=1e-6, atol=1e-7,
    )
    for expected, actual in zip(
        jax.tree.leaves(updated_states[0].params),
        jax.tree.leaves(updated_states[1].params),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
