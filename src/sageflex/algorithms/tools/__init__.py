"""Exact-shape batching, rollout, masking, and distribution primitives."""

from .advantages import gae
from .distributions import gaussian_entropy, gaussian_log_prob, sample_gaussian
from .networks import IndependentGaussianPolicy, get_activation
from .checkpoints import restore_learner_state, serialize_learner_state
from .execution_groups import (
    ExecutionGroup,
    build_execution_groups,
    group_rngs,
    unstack_group_values_by_agent,
    parameter_group_labels,
    stack_execution_groups,
    stack_group_scalars_in_agent_order,
)
from .rollout import (
    unstack_agent_actions,
    episode_next_time_indices,
    masked_mean,
    select_environment_rows,
    slice_episode_step,
    stack_agent_observations,
    zero_inactive_rows,
)

__all__ = (
    "IndependentGaussianPolicy",
    "get_activation",
    "ExecutionGroup",
    "unstack_agent_actions",
    "build_execution_groups",
    "episode_next_time_indices",
    "gae",
    "gaussian_entropy",
    "gaussian_log_prob",
    "group_rngs",
    "unstack_group_values_by_agent",
    "masked_mean",
    "parameter_group_labels",
    "restore_learner_state",
    "sample_gaussian",
    "serialize_learner_state",
    "select_environment_rows",
    "slice_episode_step",
    "stack_agent_observations",
    "stack_execution_groups",
    "stack_group_scalars_in_agent_order",
    "zero_inactive_rows",
)
