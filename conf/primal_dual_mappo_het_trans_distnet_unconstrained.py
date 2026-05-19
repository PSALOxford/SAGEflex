"""Unconstrained baseline for hierarchical case14 + IEEE13 TransDistNet."""

from copy import deepcopy

from conf.primal_dual_mappo_het_trans_distnet import config as constrained_config


network_constraint_names = (
    "distribution_voltage",
    "transmission_voltage",
    "transmission_lineflow",
)

config = deepcopy(constrained_config)
config["artifact_tag"] = "network_unconstrained"
config["constraint_lrs"] = dict(constrained_config["constraint_lrs"])
for name in network_constraint_names:
    config["constraint_lrs"][name] = 0.0
