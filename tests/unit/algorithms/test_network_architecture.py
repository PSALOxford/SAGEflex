"""Layer tuples describe actual networks, not only saved configuration."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.agents.networks import IndependentGaussianPolicy
from sageflex.algorithms.ippo import IPPOPolicy, IPPODiscretePolicy
from sageflex.algorithms.mappo import MAPPOPolicy, MAPPODiscretePolicy
from sageflex.algorithms.qmix import AgentQNetwork


@pytest.mark.parametrize("policy_class", (IPPOPolicy, IPPODiscretePolicy, MAPPOPolicy, MAPPODiscretePolicy))
def test_actor_and_critic_layer_tuples_set_actual_kernel_shapes(policy_class):
    options = dict(
        action_dim=2, hidden_dims=(128, 64, 32),
        actor_hidden_dims=(7, 5), critic_hidden_dims=(9,),
    )
    is_discrete = policy_class in (IPPODiscretePolicy, MAPPODiscretePolicy)
    if is_discrete:
        options["discrete_action_bins"] = 3
    policy = policy_class(**options)
    observations = (jnp.ones(8),)
    if policy_class in (MAPPOPolicy, MAPPODiscretePolicy):
        observations += (jnp.ones(20),)
    params = policy.init(jax.random.key(0), *observations)
    shapes = [params['params'][f'Dense_{i}']['kernel'].shape for i in range(5)]
    assert shapes == [(8, 7), (7, 5), (5, 6 if is_discrete else 2), (observations[-1].size, 9), (9, 1)]
    eager = policy.apply(params, *observations)
    compiled = jax.jit(policy.apply)(params, *observations)
    for expected, actual in zip(jax.tree.leaves(eager), jax.tree.leaves(compiled)):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("policy", (
    IndependentGaussianPolicy(action_dim=2, hidden_dims=(128, 64, 32)),
    AgentQNetwork(num_joint_actions=3, hidden_dims=(128, 64, 32)),
))
def test_actor_only_and_q_networks_use_every_declared_hidden_layer(policy):
    params = policy.init(jax.random.key(0), jnp.ones(8))
    kernels = [params['params'][f'Dense_{i}']['kernel'].shape for i in range(4)]
    assert kernels[:3] == [(8, 128), (128, 64), (64, 32)]
    assert kernels[-1][0] == 32
