"""Exact-shape batching, rollout, masking, and distribution primitives."""

from .execution_groups import (
    ExecutionGroup,
    build_execution_groups,
    group_rngs,
    group_values_to_agent_dict,
    parameter_group_labels,
    stack_execution_groups,
    stack_group_scalars_in_agent_order,
)
from .rollout import (
    actions_to_env_dict,
    episode_next_time_indices,
    gae,
    gaussian_entropy,
    gaussian_log_prob,
    masked_mean,
    sample_gaussian,
    select_env_rows,
    slice_episode_step,
    stack_agent_obs,
    zero_inactive_rows,
)

__all__ = (
    "ExecutionGroup",
    "actions_to_env_dict",
    "build_execution_groups",
    "episode_next_time_indices",
    "gae",
    "gaussian_entropy",
    "gaussian_log_prob",
    "group_rngs",
    "group_values_to_agent_dict",
    "masked_mean",
    "parameter_group_labels",
    "sample_gaussian",
    "select_env_rows",
    "slice_episode_step",
    "stack_agent_obs",
    "stack_execution_groups",
    "stack_group_scalars_in_agent_order",
    "zero_inactive_rows",
)
