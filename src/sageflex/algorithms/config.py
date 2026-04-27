"""Shared training configuration base for all SAGEflex algorithm trainers."""

from dataclasses import dataclass, field


@dataclass
class BaseTrainingConfig:
    """Fields shared by every SAGEflex trainer.

    Algorithm-specific subclasses add their own fields on top of this base.
    All fields have defaults so subclasses can freely reorder without
    triggering the "non-default after default" dataclass restriction.
    """

    num_agents: int = 0
    action_type: str = "continuous"
    action_nbins: int = 5
    seed: int = 42

    learning_rate: float = 3e-4
    num_minibatches: int = 1
    ppo_epochs: int = 4
    print_every: int = 1

    data_size: int = 30
    test_prop: float = 0.2
    algorithm_dir: str = "rl"

    constraint_coeffs: dict = field(default_factory=dict)

    gamma: float = 0.9999
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.003
    vf_coef: float = 0.25
    max_grad_norm: float = 0.5
    init_log_std: float = 0.0

    agent_configs: object = None
