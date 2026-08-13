"""Pure user configuration shared by SAGEflex algorithms and the runner."""

from dataclasses import dataclass, field
from typing import Any

from sageflex.algorithms.api import AlgorithmEntry
from sageflex.utils.time import resolve_regular_horizon


@dataclass(frozen=True)
class BaseTrainingConfig:
    """Immutable experiment intent shared by every algorithm.

    Runtime objects such as providers, environments, learner state, and output
    handles never belong here. ``build_experiment`` resolves those objects once
    from this value.
    """

    data_path: str | None = None
    """Required package subpath below the repository ``data/`` directory.

    For example, ``"hems"`` resolves to ``<repository>/data/hems``. Absolute
    paths, ``data/`` prefixes, and parent traversal are not accepted.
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

    split_seed: int = 42
    """Seed for training-episode iteration order; split membership is chronological."""

    evaluation_seed: int = 12345
    """Independent seed used for policy evaluation and rollout sampling."""

    learning_rate: float = 3e-4
    """Adam optimiser learning rate."""

    num_parallel_envs: int = 0
    """Number of vectorized environment instances executed simultaneously.

    Every training instance contributes one rollout of
    ``num_envstep_per_update`` steps before the learner update begins.
    """

    hours: float = 24.0
    """Physical duration of one episode in hours."""

    dt: float = 0.25
    """Physical timestep in hours; ``0.25`` means 15 minutes."""

    episode_length: int = field(init=False, metadata={"resolved": True})
    """Resolved number of timesteps, derived exactly as ``hours / dt``."""

    num_minibatches: int = 1
    """Number of minibatches per PPO epoch."""

    ppo_epochs: int = 4
    """Number of PPO optimisation epochs per rollout."""

    chunk_updates: int = 10
    """Learner updates between normal host logging/checkpoint boundaries."""

    checkpoint_every_chunks: int = 1
    """Completed runner chunks between atomic resumable checkpoints."""

    validation_every_chunks: int = 1
    """Runner chunks between held-out validation evaluations when configured."""

    selection_strategy: str = "final"
    """Explicit policy-selection strategy: ``"validation"`` or ``"final"``.

    Python config files must declare this field. ``"validation"`` evaluates
    update zero and later validation boundaries, while ``"final"`` deliberately
    publishes the last training policy without reserving validation data.
    """

    validation_seeds: tuple[int, ...] = ()
    """Environment RNG seeds averaged on the same fixed validation timeline."""

    constraint_regime: str | None = None
    """RL constraint protocol derived from the selected algorithm."""

    feasibility_tolerance: float | None = None
    """Maximum validation violation accepted by hard-constrained RL."""

    debug_per_update: bool = False
    """Allow per-update host metrics for interactive debugging only."""

    test_prop: float = 0.2
    """Fraction of episodes held out for evaluation."""

    validation_prop: float = 0.0
    """Fraction of episodes held out for validation."""

    environment: type[Any] | None = None
    """Required module-level environment class imported by the Python config.

    Built-in and project-local experiments both provide one
    :class:`~sageflex.envs.SAGEflexBase` subclass directly. The artifact layer
    records its module-qualified identity and source provenance. The ``None``
    dataclass default supports inherited config schemas only; ``load_config``
    rejects it for every executable experiment.
    """

    algorithm_entry: AlgorithmEntry | None = field(
        default=None,
        repr=False,
        compare=False,
        metadata={"artifact": False},
    )
    """Loader-owned project-local algorithm entry.

    Config modules expose this as a separate module variable named
    ``algorithm_entry``. It is excluded from scientific config identity because
    its exact imported source is recorded by callable provenance instead.
    """

    env_kwargs: dict = field(default_factory=dict)
    """Optional environment-specific arguments; ``hours`` and ``dt`` are top-level."""

    constraint_coeffs: dict = field(default_factory=dict)
    """Fixed soft-constraint penalty coefficients keyed by constraint name."""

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

    agent_configs: list[dict[str, Any]] | None = None
    """Required list of per-agent configuration dictionaries. Each entry must
    include an ``agent_name`` and a ``devices`` list. See :doc:`/training` for
    the full device schema."""

    profile_data: dict | None = None
    """Required profile assignments and their static assignment seed.

    The initialized package location is the separate top-level ``data_path``.
    """

    data_storage: str = "auto"
    """Compact data backing: ``"auto"``, ``"memory"``, or ``"disk"``."""

    run_root: str = "runs"
    """Directory containing authoritative versioned run bundles."""

    run_name: str | None = None
    """Optional readable run-directory prefix; scientific identity ignores it."""

    tracking_mode: str = "disabled"
    """Optional W&B mirror mode: ``disabled``, ``offline``, or ``online``."""

    tracking_project: str = "sageflex"
    """W&B project used only when optional tracking is enabled."""

    tracking_entity: str | None = None
    """Explicit W&B user or organization for a stable remote run identity."""

    source_path: str | None = field(
        default=None,
        repr=False,
        compare=False,
        metadata={"artifact": False},
    )
    """Absolute loader provenance used to copy the original config into a run.

    This is not experiment intent and is excluded from the resolved-config
    fingerprint. Config files cannot set it themselves.
    """

    def __post_init__(self) -> None:
        hours, dt, episode_length = resolve_regular_horizon(self.hours, self.dt)
        object.__setattr__(self, "hours", hours)
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "episode_length", episode_length)
