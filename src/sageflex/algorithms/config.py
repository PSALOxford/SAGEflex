"""Pure user configuration shared by SAGEflex algorithms and the runner."""

from dataclasses import dataclass, field
from typing import Any, Literal
from pathlib import Path
from collections.abc import Callable

from sageflex.algorithms.api import AlgorithmDefinition

SelectionCriterion = Literal["reward", "constraint"]


@dataclass
class BaseTrainingConfig:
    """Editable experiment settings shared by every algorithm.

    Runtime objects such as providers, environments, learner state, and output
    handles never belong here. ``build_experiment`` resolves those objects once
    from this value.
    """

    algorithm: AlgorithmDefinition | None = field(
        default=None,
        repr=False,
        compare=False,
        metadata={"artifact": False},
    )
    """Direct algorithm definition selected by the Python config."""

    data_path: str | Path | None = None
    """Input package. Relative paths start under the project ``data/`` folder.

    For example, ``"hems"`` and ``"data/hems"`` refer to the same package.
    Use an absolute path to read a dataset outside the project.
    """

    action_type: str = "continuous"
    """Action space type — ``"continuous"`` or ``"discrete"``."""

    discrete_action_bins: int = 5
    """Number of discrete bins per action dimension. Only used when
    ``action_type="discrete"``."""

    seed: int = 42
    """JAX seed for environment initialisation and training, in [0, 2**32 - 1]."""

    training_episode_order_seed: int = 42
    """Seed for training-episode iteration order; split membership is chronological."""

    evaluation_seed: int = 12345
    """Independent JAX evaluation/rollout seed, in [0, 2**32 - 1]."""

    learning_rate: float = 3e-4
    """Adam optimiser learning rate."""

    num_parallel_envs: int = 0
    """Number of vectorized environment instances executed simultaneously.

    Every training instance contributes
    ``steps_per_environment_per_update`` steps before the learner update begins.
    """

    training_device_ids: tuple[int, ...] | None = None
    """Local JAX device indices for environment-axis data parallelism.

    ``None`` keeps the default single-device path. For example, ``(0, 1)``
    splits the global ``num_parallel_envs`` evenly across two same-model GPUs.
    Each device retains a full network, policy and optimizer replica. Device
    indices refer to ``jax.local_devices()`` after CUDA_VISIBLE_DEVICES filtering.
    This is single-host execution, not network or parameter partitioning.
    """

    hours: float = 24.0
    """Physical duration of one episode in hours."""

    dt: float = 0.25
    """Physical timestep in hours; ``0.25`` means 15 minutes."""

    updates_per_chunk: int = 10
    """Number of learner updates per chunk reported to the host."""

    checkpoint_interval_chunks: int = 1
    """Number of completed chunks between resume-checkpoint saves."""

    max_resume_checkpoints: int | None = None
    """Keep the newest N resume checkpoints; ``None`` keeps all (default).

    Old checkpoints are removed only after a successful atomic save.
    Inference policies, including the validation-selected policy, are not removed.
    """

    evaluation_batch_size: int = 16
    """Independent episodes per compiled validation/evaluation call.

    Episodes execute sequentially inside JAX to preserve RNG and policy state;
    this reduces host overhead, not episode count. The last batch is exact-size.
    ``1`` uses single-episode execution. Chronological carry and explicit initial
    states retain the single-episode host reset boundary.
    """

    validation_interval_chunks: int = 1
    """Runner chunks between held-out validation evaluations when configured."""

    selection_strategy: Literal["final", "validation"] = "final"
    """Explicit policy-selection strategy: ``"validation"`` or ``"final"``.

    ``"validation"`` ranks checkpoints on held-out episodes. ``"final"`` always
    publishes the last policy, even when validation monitoring is enabled.
    """

    selection_criterion: SelectionCriterion | None = None
    """Rank validation policies by reward or by feasibility and economic cost.

    Defaults to reward for fixed penalties and constraint for primal-dual training.
    Final selection does not rank policies.
    """

    validation_seeds: tuple[int, ...] = ()
    """Environment RNG seeds used to evaluate the same validation timeline.

    Set these seeds and a positive ``validation_fraction`` to monitor validation
    at update zero, at the configured interval and at the last update.
    """

    feasibility_tolerance: float | None = None
    """Maximum seed-mean normalized violation for constraint-based validation."""

    log_each_update: bool = False
    """Allow per-update host metrics for interactive debugging only."""

    validation_fraction: float = 0.0
    """Fraction of complete episodes reserved at the end of the training dataset."""

    environment: type[Any] | None = None
    """Environment class for the experiment.

    Built-in and project-local experiments both provide one
    :class:`~sageflex.envs.GridEnv` subclass directly. The artifact layer
    records its module-qualified identity and source provenance. The ``None``
    dataclass default supports inherited config schemas only. Supply a class
    before building an experiment.
    """

    environment_options: dict = field(default_factory=dict)
    """Optional environment-specific arguments; ``hours`` and ``dt`` are top-level."""

    constraint_penalties: dict = field(default_factory=dict)
    """Fixed penalty coefficients keyed by constraint name."""

    max_gradient_norm: float = 0.5
    """Maximum norm for gradient clipping."""

    agent_configs: list[dict[str, Any]] | None = None
    """Required list of per-agent configuration dictionaries. Each entry must
    include an ``agent_name`` and a ``devices`` list. See :doc:`/reference/devices` for
    the full device schema."""

    profile_assignments: dict | None = None
    """Required profile assignments and their static assignment seed.

    The initialized package location is the separate top-level ``data_path``.
    """

    data_storage: str = "auto"
    """Profile storage mode: ``"auto"``, ``"memory"``, or ``"disk"``."""

    episode_provider_factory: Callable[..., Any] | None = None
    """Optional factory called by ``build_episode_provider``.

    Receives the config and keyword arguments ``purpose``, ``config_path``,
    ``data_path``, ``saved_split_episode_ids`` and ``normalization_stats``. The run snapshot
    preserves this factory for resume and evaluation. ``None`` uses Grain.
    """

    runs_directory: str = "results/runs"
    """Directory containing authoritative versioned run bundles."""

    run_name: str | None = None
    """Optional readable run-directory prefix; scientific identity ignores it."""

    tracking_mode: str = "disabled"
    """Optional W&B mirror mode: ``disabled``, ``offline``, or ``online``."""

    tracking_project: str = "sageflex"
    """W&B project used only when optional tracking is enabled."""

    tracking_entity: str | None = None
    """Explicit W&B user or organization for a stable remote run identity."""

    config_source_path: str | None = field(
        default=None,
        repr=False,
        compare=False,
        metadata={"artifact": False},
    )
    """Absolute source path used to copy the original config into a run.

    This is not experiment intent and is excluded from the resolved-config
    fingerprint. Config files cannot set it themselves.
    """

    _loaded_source_hashes: dict[str, str] = field(
        default_factory=dict,
        repr=False,
        compare=False,
        kw_only=True,
        metadata={"artifact": False},
    )
    """Loader-owned hashes of executed local source, not experiment settings.

    The owning import scope also records deferred imports in this dictionary.
    Training checks it before capturing source so a notebook cannot train an
    old Python object while saving a newer file as its implementation.
    """

    def __post_init__(self) -> None:
        self.hours = float(self.hours)
        self.dt = float(self.dt)
        if self.algorithm is not None:
            self.resolve_selection()

    def resolve_selection(self) -> None:
        """Apply the algorithm default and check the requested validation ranking."""
        if self.selection_criterion is None:
            self.selection_criterion = "constraint" if self.primal_dual else "reward"
        if self.selection_strategy not in ("final", "validation"):
            raise ValueError("selection_strategy must be 'final' or 'validation'.")
        if self.selection_strategy == "final" and not (
            self.validation_fraction > 0 and self.validation_seeds
        ):
            return
        if self.selection_criterion == "constraint":
            if self.selection_strategy == "validation" and self.feasibility_tolerance is None:
                raise ValueError("Constraint selection requires feasibility_tolerance.")
        elif self.selection_criterion != "reward":
            raise ValueError("selection_criterion must be 'reward' or 'constraint'.")
        elif self.primal_dual:
            raise ValueError("Primal-dual validation requires selection_criterion='constraint'.")

    @property
    def episode_length(self) -> int:
        """Number of steps for the current episode duration and time step."""
        return round(self.hours / self.dt)

    @property
    def algorithm_name(self) -> str:
        """Stable artifact label of the selected algorithm definition."""
        if self.algorithm is None:
            raise ValueError("config.algorithm must be an AlgorithmDefinition.")
        return self.algorithm.name

    @property
    def primal_dual(self) -> bool:
        """Whether the algorithm updates multipliers instead of using fixed penalties."""
        if self.algorithm is None:
            raise ValueError("config.algorithm must be an AlgorithmDefinition.")
        return self.algorithm.primal_dual

    @property
    def num_agents(self) -> int:
        """Number of configured agents."""
        return 0 if self.agent_configs is None else len(self.agent_configs)
