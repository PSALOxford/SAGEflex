"""Shared training configuration base for all SAGEflex algorithm trainers."""

from dataclasses import dataclass, field

from ..data.providers import BaseEpisodeProvider


@dataclass
class BaseTrainingConfig:
    """Fields shared by every SAGEflex trainer.

    Algorithm-specific subclasses add their own fields on top of this base.
    All fields have defaults so subclasses can freely reorder without
    triggering the "non-default after default" dataclass restriction.
    """

    num_agents: int = 0
    """Number of agents. Derived automatically from the length of
    ``agent_configs`` by the config loader; does not need to be set explicitly."""

    action_type: str = "continuous"
    """Action space type — ``"continuous"`` or ``"discrete"``."""

    action_nbins: int = 5
    """Number of discrete bins per action dimension. Only used when
    ``action_type="discrete"``."""

    seed: int = 42
    """Base random seed for environment initialisation and training."""

    learning_rate: float = 3e-4
    """Adam optimiser learning rate."""

    episodes_per_batch: int = 0
    """Number of episodes per batch for training and/or evaluation."""

    episode_length: int = 0
    """Number of timesteps in each episode. Must match the environment horizon."""

    num_minibatches: int = 1
    """Number of minibatches per PPO epoch."""

    ppo_epochs: int = 4
    """Number of PPO optimisation epochs per rollout."""

    print_every: int = 1
    """How often (in steps) to print training progress."""

    test_prop: float = 0.2
    """Fraction of episodes held out for evaluation."""

    validation_prop: float = 0.0
    """Fraction of episodes held out for validation."""

    algorithm_dir: str = "rl"
    """Subdirectory under ``outputs/`` where artefacts are saved."""

    artifact_tag: str | None = None
    """Optional short label used in saved checkpoint/result filenames."""

    env_name: str | None = None
    """Optional registered environment name. If unset, ``network_name`` is used
    for backwards-compatible environment selection."""

    env_kwargs: dict = field(default_factory=dict)
    """Optional keyword arguments passed through to the selected environment."""

    constraint_coeffs: dict = field(default_factory=dict)
    """Fixed penalty coefficients keyed by constraint name. Used by IPPO and
    by the primal-dual trainer when ``constraint_mode="fixed"``."""

    gamma: float = 0.9999
    """Discount factor for future rewards."""

    gae_lambda: float = 0.95
    """Lambda parameter for Generalised Advantage Estimation."""

    clip_eps: float = 0.2
    """PPO clipping parameter controlling the size of policy updates."""

    ent_coef: float = 0.003
    """Entropy regularisation coefficient."""

    vf_coef: float = 0.25
    """Weight of the value function loss term."""

    max_grad_norm: float = 0.5
    """Maximum norm for gradient clipping."""

    init_log_std: float = 0.0
    """Initial log standard deviation for Gaussian policies. Only relevant for
    continuous action spaces."""

    agent_configs: object = None
    """Required list of per-agent configuration dictionaries. Each entry must
    include an ``agent_name`` and a ``devices`` list. See :doc:`/training` for
    the full device schema."""

    episode_provider: BaseEpisodeProvider | None = None
    """EpisodeProvider instance responsible for loading and serving timeseries data
    in batches during training and evaluation."""

    device_data: dict[str, dict] = field(default_factory=dict)
    """One strict ``path``/``shared`` CSV configuration per used device type."""

    data_storage: str = "auto"
    """Compact data backing: ``"auto"``, ``"memory"``, or ``"disk"``."""
