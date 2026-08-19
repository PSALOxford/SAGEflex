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
from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters
from sageflex.envs.tools.differentiability import (
    DISTNET_IMPLICIT_ACTION_DIFFERENTIABILITY,
)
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
def test_gradient_policy_updates_and_reloads_on_certified_distnet(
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
            distribution_pf_mode="implicit_bicgstab",
            capacity_scale=1.0,
        ),
    )
    assert (
        environment.differentiability_signature
        == DISTNET_IMPLICIT_ACTION_DIFFERENTIABILITY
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
        algorithm=algorithm_definition.name,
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


def test_gradma_excludes_forward_power_flow_failures() -> None:
    """A finite derivative at a failed fixed point is not a usable gradient."""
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
            distribution_pf_mode="implicit_bicgstab",
            capacity_scale=1.0,
        ),
    )
    config = GradMAConfig(
        algorithm="gradma",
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
        GRADMA_DEFINITION.build_learner(
            replace(
                config,
                constraint_penalties={"network_failure": 1.0},
            ),
            environment,
        )
    learner = GRADMA_DEFINITION.build_learner(config, environment)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    _, metrics = learner.update(learner_state, next(provider))
    metrics_by_name = dict(
        zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True)
    )

    assert metrics_by_name["vio_network_failure"] == 1.0
    assert metrics_by_name["invalid_environment_gradient_fraction"] == 1.0
    assert metrics_by_name["environment_gradient_norm"] == 0.0
