"""Keep the two batteries at C and share the weights for A and B."""

from distnet_mappo_split import config as split

config = dict(
    split,
    run_name="distribution_mappo_shared",
    agent_parameter_groups={"A": "one_battery", "B": "one_battery"},
)
