"""End-to-end checks for the GradMA and GradMAP public learner boundary."""

from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.api import build_environment_metadata
from sageflex.algorithms.gradma import (
    GRADMA,
    PRDL_GRADMA,
    PrimalDualTrainingConfig as PrimalDualGradMAConfig,
    TrainingConfig as GradMAConfig,
)
from sageflex.algorithms.gradmap import (
    GRADMAP,
    PRDL_GRADMAP,
    PrimalDualTrainingConfig as PrimalDualGradMAPConfig,
    TrainingConfig as GradMAPConfig,
)
from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.envs import DistNetEnv, HEMS
from sageflex.envs.distnet_env import EnvironmentParameters
from envs.test_distnet_env import _provider_for


@pytest.mark.parametrize(
    ("definition", "config_class"),
    ((GRADMA, GradMAConfig), (GRADMAP, GradMAPConfig)),
)
def test_environment_checkpoint_preserves_heterogeneous_learner_update(definition, config_class):
    agents = _agent_configs()
    agents[1]["devices"].append({
        "type": "battery", "device_name": "second_battery",
        "capacity": 8.0, "max_power": 3.0,
    })
    provider = _provider_for(agents, episode_length=4, num_parallel_envs=2)
    env = DistNetEnv(
        agent_configs=agents, hours=4, dt=1.0, episode_provider=provider,
        environment_parameters=EnvironmentParameters(capacity_scale=1.0),
    )
    config = config_class(
        algorithm=definition, environment=DistNetEnv, network_name="ieee13",
        hidden_dims=(8,), hours=4, dt=1.0, num_parallel_envs=2,
        steps_per_environment_per_update=4, training_updates=2,
        agent_configs=agents, constraint_penalties={"voltage": 1.0},
        **({"proximal_updates": 2} if definition is GRADMAP else {}),
    )
    plain = definition.build_learner(config, env)
    checkpointed = definition.build_learner(
        replace(config, checkpoint_environment_step=True), env,
    )
    initial = plain.initialize(jax.random.PRNGKey(7))
    batch = next(iter(provider))
    expected = plain.update(initial, batch)
    actual = checkpointed.update(initial, batch)
    for before, after in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(after, before, rtol=2e-5, atol=2e-6)
    metrics = dict(zip(plain.metric_names, np.asarray(actual[1].metric_values), strict=True))
    assert metrics["environment_gradient_norm"] > 0.0
    assert metrics["invalid_environment_gradient_fraction"] == 0.0
    provider.close()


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


@pytest.mark.parametrize("definition,config_class", ((GRADMA, GradMAConfig), (GRADMAP, GradMAPConfig)))
def test_bad_adjoint_components_are_reported_without_rejecting_finite_learning(definition, config_class):
    """One infinite adjoint component must not suppress the finite component."""
    from sageflex.networks.implicit import attach_implicit_vjp

    def residual(root, powers, context):
        return root - powers

    def partial_adjoint(apply, cotangent, root, powers, context, solver_context):
        return cotangent.at[1].set(jnp.inf)

    class PartialAdjointHEMS(HEMS):
        def network_step(self, state, p, q, *, adjoint_diagnostic=None):
            state, flow, voltage = super().network_step(state, p, q)
            imports = attach_implicit_vjp(residual, partial_adjoint,
                p, p, (), (), True, adjoint_diagnostic)
            return state, flow.replace(substation_p_kW=imports.sum()), voltage

        def rewards(self, previous, actions, devices, agents, flow, next_state, costs, constraints):
            return super().rewards(previous, actions, devices, agents, flow, next_state,
                costs, constraints) - .01 * flow.substation_p_kW

    agents = _agent_configs()
    provider = _provider_for(agents, episode_length=2, num_parallel_envs=2, network_requirements=())
    env = PartialAdjointHEMS(agent_configs=agents, hours=2, dt=1., episode_provider=provider)
    config = config_class(algorithm=definition, environment=PartialAdjointHEMS,
        hidden_dims=(8,), hours=2, dt=1., num_parallel_envs=2,
        steps_per_environment_per_update=2, training_updates=1, agent_configs=agents,
        **({"proximal_updates": 2} if definition is GRADMAP else {}))
    learner = definition.build_learner(config, env)
    initial = learner.initialize(jax.random.PRNGKey(7))
    updated, metrics = learner.update(initial, next(provider))
    named = dict(zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True))
    assert named['invalid_environment_gradient_fraction'] == 1.
    assert named['rejected_environment_gradient_fraction'] == 0.
    assert named['environment_gradient_norm'] > 0.
    assert all(np.all(np.isfinite(a)) for a in jax.tree.leaves(updated.params))
    assert any(np.any(a != b) for a,b in zip(jax.tree.leaves(initial.params), jax.tree.leaves(updated.params)))
    provider.close()


@pytest.mark.parametrize(
    ("algorithm_definition", "config_factory"),
    (
        (GRADMA, GradMAConfig),
        (PRDL_GRADMA, PrimalDualGradMAConfig),
        (GRADMAP, GradMAPConfig),
        (PRDL_GRADMAP, PrimalDualGradMAPConfig),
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
        {"proximal_updates": 2} if algorithm_definition.name.endswith("gradmap") else {}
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
        hidden_dims=(16,),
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
    ((GRADMA, GradMAConfig), (GRADMAP, GradMAPConfig)),
)
def test_gradient_policy_excludes_forward_power_flow_failures(
    algorithm_definition,
    config_factory,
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
        hidden_dims=(16,),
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
    learner = algorithm_definition.build_learner(config, environment)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    updated_state, metrics = learner.update(learner_state, next(provider))
    metrics_by_name = dict(
        zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True)
    )

    assert "vio_network_failure" not in metrics_by_name
    assert metrics_by_name["rejected_environment_gradient_fraction"] == 1.0
    assert metrics_by_name["environment_gradient_norm"] == 0.0
    assert metrics_by_name["policy_std_mean"] == pytest.approx(
        np.exp(config.initial_log_std)
    )
    assert metrics_by_name["entropy"] == pytest.approx(
        config.initial_log_std + 0.5 * np.log(2.0 * np.pi * np.e)
    )
    for initial, updated in zip(
        jax.tree.leaves(learner_state.params),
        jax.tree.leaves(updated_state.params),
        strict=True,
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
    config = GradMAConfig(hidden_dims=(16,),
        algorithm=GRADMA,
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
    learner = GRADMA.build_learner(config, environment)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    _, metrics = learner.update(learner_state, next(provider))
    metrics_by_name = dict(
        zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True)
    )

    assert metrics_by_name["invalid_environment_gradient_fraction"] == 0.0


class _EarlyTerminatingHEMS(HEMS):
    """Each scenario has one or two valid task steps inside a four-row profile."""

    def termination(
        self,
        previous_state,
        next_state,
        rewards,
        costs,
        constraints,
        power_flow_output,
    ):
        del previous_state, rewards, costs, constraints, power_flow_output
        stop_after = jnp.where(
            next_state.profile_values["agent"]["import_price"][0] < 0.3,
            1,
            2,
        )
        return next_state.t >= stop_after


@pytest.mark.parametrize(
    ("definition", "config_class"),
    ((PRDL_GRADMA, PrimalDualGradMAConfig), (PRDL_GRADMAP, PrimalDualGradMAPConfig)),
)
def test_episode_accumulation_matches_full_batch_with_unequal_valid_steps(definition, config_class):
    """Partitioning episodes must preserve masks, Adam and primal-dual schedules."""
    class MixedStatusHEMS(_EarlyTerminatingHEMS):
        def network_step(self, state, p, q, *, adjoint_diagnostic=None):
            network_state, flow, voltage = super().network_step(state, p, q)
            converged = state.profile_values["agent"]["import_price"][0] < 0.6
            return network_state, flow.replace(status=flow.status.replace(converged=converged)), voltage

        def termination(self, previous_state, next_state, rewards, costs, constraints, power_flow_output):
            stop_after = jnp.where(next_state.profile_values["agent"]["import_price"][0] < 0.3, 1, 4)
            return next_state.t >= stop_after

    agents = _agent_configs()
    agents[1]["devices"].append({
        "type": "battery", "device_name": "second_battery", "capacity": 8.0,
        "max_power": 3.0,
    })
    provider = _provider_for(agents, episode_length=4, num_parallel_envs=10, network_requirements=())
    env = MixedStatusHEMS(agent_configs=agents, hours=4, dt=1., episode_provider=provider)
    batch = next(provider)
    batch["agent"]["import_price"] = batch["agent"]["import_price"].at[5:].set(0.4).at[8:].set(0.7)
    config = config_class(
        algorithm=definition, environment=MixedStatusHEMS, agent_configs=agents,
        hours=4, dt=1., num_parallel_envs=10, steps_per_environment_per_update=4,
        hidden_dims=(8,), dual_updates=3, policy_updates_per_dual_update=1,
        dual_learning_rates={"soc_end": 1.0, "gen_ramp": 1.0},
        **({"proximal_updates": 3, "initial_proximal_coefficient": 100.0}
           if definition is PRDL_GRADMAP else {}),
    )
    full = definition.build_learner(config, env)
    explicit = definition.build_learner(replace(config, episode_batch_size=10), env)
    accumulated = definition.build_learner(replace(config, num_parallel_envs=5, episode_batch_size=10), env)
    initial = full.initialize(jax.random.PRNGKey(7))
    assert accumulated.episode_batch_size == full.episode_batch_size == 10
    states = [initial, initial, initial]
    for _ in range(3):
        outputs = [learner.update(state, batch) for learner, state in zip((full, explicit, accumulated), states, strict=True)]
        for expected, actual in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1]), strict=True):
            np.testing.assert_array_equal(actual, expected)
        for expected, actual in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[2]), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        states = [output[0] for output in outputs]
    metrics = dict(zip(full.metric_names, np.asarray(outputs[2][1].metric_values), strict=True))
    assert metrics["rejected_environment_gradient_fraction"] == pytest.approx(0.2)
    assert metrics["environment_gradient_norm"] > 0
    assert np.any(np.asarray(states[2].constraint_multipliers) > 0)
    if definition is PRDL_GRADMAP:
        assert float(states[2].proximal_coefficient) != config.initial_proximal_coefficient
    provider.close()


@pytest.mark.parametrize(
    ("algorithm_definition", "config_factory"),
    ((GRADMA, GradMAConfig), (GRADMAP, GradMAPConfig)),
)
def test_gradient_policy_masks_completed_episodes(
    algorithm_definition,
    config_factory,
) -> None:
    """Post-terminal profiles must not change the policy update or its metrics."""
    agents = [
        {
            "agent_name": "home",
            "devices": [{"type": "gen", "device_name": "generator"}],
        }
    ]
    provider = _provider_for(
        agents,
        episode_length=4,
        num_parallel_envs=2,
        network_requirements=(),
    )
    episode_batch = next(provider)
    episode_batch["agent"]["import_price"] = (
        episode_batch["agent"]["import_price"].at[1].set(0.4)
    )
    changed_tail = jax.tree.map(lambda profile: profile, episode_batch)
    for price_signal in ("import_price", "export_price"):
        changed_tail["agent"][price_signal] = (
            episode_batch["agent"][price_signal].at[..., 2:].set(50.0)
        )
    environment = _EarlyTerminatingHEMS(
        agent_configs=agents,
        hours=4,
        dt=1,
        episode_provider=provider,
    )
    options = {"proximal_updates": 2} if algorithm_definition is GRADMAP else {}
    config = config_factory(
        algorithm=algorithm_definition,
        environment=_EarlyTerminatingHEMS,
        agent_configs=agents,
        hours=4,
        dt=1,
        num_parallel_envs=2,
        steps_per_environment_per_update=4,
        training_updates=1,
        hidden_dims=(4,),
        **options,
    )
    learner = algorithm_definition.build_learner(config, environment)
    initial = learner.initialize(jax.random.key(7))
    updated_states = []
    metrics_by_batch = []
    for batch in (episode_batch, changed_tail):
        updated, metrics = learner.update(initial, batch)
        named_metrics = dict(
            zip(
                learner.metric_names,
                np.asarray(metrics.metric_values),
                strict=True,
            )
        )
        assert np.all(np.isfinite(metrics.metric_values))
        assert named_metrics["invalid_environment_gradient_fraction"] == 0.0
        assert named_metrics["environment_gradient_norm"] > 0.0
        updated_states.append(updated)
        metrics_by_batch.append(metrics.metric_values)

    np.testing.assert_allclose(
        metrics_by_batch[0],
        metrics_by_batch[1],
        rtol=1e-6,
        atol=1e-7,
    )
    for expected, actual in zip(
        jax.tree.leaves(updated_states[0].params),
        jax.tree.leaves(updated_states[1].params),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
