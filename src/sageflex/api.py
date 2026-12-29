"""Dependency-light public Python API."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from sageflex.algorithms.api import TrainingResult
    from sageflex.data.providers import BaseEpisodeProvider
    from sageflex.evaluation.policy import EvaluationMode, EvaluationResult
    from sageflex.algorithms.api import (
        AlgorithmDefinition,
        EnvironmentMetadata,
        Learner,
    )
    from sageflex.env_tools.interface import SAGEflexEnv
    from sageflex.algorithm_tools.sweeps import SweepSelection, SweepSpec
    from matplotlib.animation import FuncAnimation
    from matplotlib.axes import Axes
    from sageflex.viz_tools.animation import AnimationTopology


RuntimePurpose = Literal["training", "evaluation"]


@dataclass(slots=True)
class ExperimentRuntime:
    """Built experiment resources owned by one host-side context.

    Attributes
    ----------
    config : object
        Loaded, algorithm-specific experiment configuration.
    config_path : pathlib.Path or None
        Source file used to resolve project-local paths and imports.
    purpose : {'training', 'evaluation'}
        Selects permitted data splits and whether to construct a learner.
    algorithm_definition : AlgorithmDefinition
        Algorithm selected by the configuration.
    episode_provider : BaseEpisodeProvider
        Profile reader with chronological split membership.
    environment : SAGEflexEnv
        Built environment. Its reset/step operations accept JAX arrays.
    environment_metadata : EnvironmentMetadata
        Ordered agent names, observation/action specs and constraint names.
    learner : Learner or None
        Learner for training; ``None`` for evaluation.

    Notes
    -----
    Use this object in a ``with`` block. Leaving the block closes the episode
    provider. The runtime itself is a Python resource, not a JAX PyTree.
    """

    config: Any
    config_path: Path | None
    purpose: RuntimePurpose
    algorithm_definition: AlgorithmDefinition
    episode_provider: BaseEpisodeProvider
    environment: SAGEflexEnv
    environment_metadata: EnvironmentMetadata
    learner: Learner | None
    evaluation_source: dict[str, Any] | None = None

    def __enter__(self) -> ExperimentRuntime:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def close(self) -> None:
        self.episode_provider.close()


def verify_data(
    dataset_path: str | Path = "data",
    *,
    config: Any | None = None,
    dt: float | None = None,
    independent_segment_hours: float | None = None,
    write_certificate: bool = True,
    print_fn: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    """Verify ``train/`` and each sibling evaluation folder under ``dataset_path``.

    Each non-hidden sibling directory is an evaluation dataset.
    Supply ``dt`` in hours, e.g. 0.25 for 15 minutes. A training configuration
    supplies ``dt`` and custom schemas. An existing training manifest also
    records the interval. Set ``independent_segment_hours=24`` for independent
    days.

    Return reports keyed by folder name. Each folder gets its own manifest
    and verification certificate unless ``write_certificate`` is false.
    """
    from sageflex.data.profile_manifest import require_matching_profile_interval
    from sageflex.data.terminal import DataTerminalUI
    from sageflex.data.verification import verify_data_package

    root = Path(dataset_path).expanduser().resolve()
    train = root / "train"
    if not train.is_dir():
        raise FileNotFoundError(f"Missing required training folder: {train}")
    if dt is None and config is not None:
        dt = config.dt
    interval = None
    if dt is not None:
        interval = round(float(dt) * 3600)
        require_matching_profile_interval(interval, dt)
        if config is not None and dt != config.dt:
            require_matching_profile_interval(interval, config.dt)
    segment = (
        None if independent_segment_hours is None
        else round(float(independent_segment_hours) * 3600)
    )
    terminal_ui = DataTerminalUI.for_current_terminal() if print_fn is print else None
    reports = {}
    evaluation_folders = sorted(
        path for path in root.iterdir()
        if path != train and path.is_dir() and not path.name.startswith(".")
    )
    for number, folder in enumerate((train, *evaluation_folders), start=1):
        if terminal_ui is not None:
            terminal_ui.show_header("Verify profile data")
            terminal_ui.section(number, folder.name)
        report = verify_data_package(
            folder, config=config, interval_seconds=interval,
            independent_segment_seconds=segment, write_certificate=write_certificate,
            print_fn=print_fn, terminal_ui=terminal_ui,
        )
        reports[folder.name] = report
        interval = report["time_axis"]["interval_seconds"]
    return reports


def load_config(config_path: str | PathLike[str]) -> Any:
    """Load an experiment from an executable Python configuration file.

    Parameters
    ----------
    config_path : str or os.PathLike
        Path to a Python file defining a dictionary named ``config``.
        Relative paths are resolved from the working directory.

    Returns
    -------
    config : dataclass
        Editable configuration of the selected algorithm. It includes the
        resolved episode length and the configuration's source path.

    Notes
    -----
    Executes the file and its imports on the host. Load only trusted Python
    files. This call does not prepare data or start training and cannot run
    inside ``jax.jit``.

    Examples
    --------
    From the project in :doc:`/how-to/configure-experiment`:

    >>> import sageflex
    >>> config = sageflex.load_config('conf/ippo.py')
    >>> config.episode_length
    96
    """
    from sageflex.algorithm_tools.configuration import load_config as _load_config

    return _load_config(config_path)


def build_environment(
    config: Any,
    *,
    data_split: str,
    episode_provider: BaseEpisodeProvider,
) -> SAGEflexEnv:
    """Construct an environment using an existing episode provider.

    Parameters
    ----------
    config : dataclass
        Loaded configuration containing the environment class, device layout,
        physical timestep and network options.
    data_split : str
        Split permitted by the supplied provider, normally ``'train'`` or
        ``'test'``. This call does not select or create profile files.
    episode_provider : BaseEpisodeProvider
        Existing provider for the configured agents and horizon. The caller
        owns its lifetime; this function does not close it.

    Returns
    -------
    environment : SAGEflexEnv
        Constructed environment with fixed observation/action specs. No reset
        or transition has run.

    Notes
    -----
    Host-only construction may read network files and allocate solver arrays.
    Prefer :func:`sageflex.build_experiment` when a provider is not already
    available. Call ``reset`` and ``step`` on the returned environment to run
    the JAX numerical operations.

    Examples
    --------
    Reuse the provider owned by an experiment context:

    >>> with sageflex.build_experiment(config, purpose='training') as runtime:
    ...     environment = sageflex.build_environment(
    ...         config, data_split='train',
    ...         episode_provider=runtime.episode_provider,
    ...     )
    """
    if episode_provider.interval_seconds is not None:
        from sageflex.data.profile_manifest import require_matching_profile_interval

        require_matching_profile_interval(episode_provider.interval_seconds, config.dt)
    if episode_provider.episode_length != config.episode_length:
        raise ValueError("The episode provider and environment need the same episode length.")
    return config.environment(
        agent_configs=config.agent_configs,
        hours=config.hours,
        dt=config.dt,
        data_split=data_split,
        network_name=config.network_name,
        action_type=config.action_type,
        discrete_action_bins=config.discrete_action_bins,
        episode_provider=episode_provider,
        **config.environment_options,
    )


def build_experiment(
    config: Any,
    *,
    purpose: RuntimePurpose,
    config_path: str | Path | None = None,
    data_path: str | PathLike[str] | None = None,
    normalization_stats: Mapping[str, Any] | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> ExperimentRuntime:
    """Build the data reader, environment and optional learner for a config.

    Parameters
    ----------
    config : dataclass
        Configuration returned by :func:`sageflex.load_config`. Its data
        package must already have passed ``verify-data``.
    purpose : {'training', 'evaluation'}
        Training permits train/validation data and builds a learner with
        ``config.num_parallel_envs``. Evaluation traverses the evaluation package,
        builds a one-environment provider and leaves ``learner=None``.
    config_path : str or pathlib.Path, optional
        Source file for project-relative data paths. Defaults to the source
        path recorded by ``load_config``.
    data_path : str or os.PathLike, optional
        Required for evaluation. Relative evaluation paths resolve under
        the project's ``data/`` directory. Training uses ``config.data_path``
        unless you supply a direct path.
    normalization_stats : mapping, optional
        Training statistics for evaluation. Saved policies reuse the run artifacts.
    saved_split_episode_ids : mapping of str to sequence of int, optional
        Episode IDs for each training split. Checkpoint resume reuses these
        IDs to retain the original membership.

    Returns
    -------
    runtime : ExperimentRuntime
        Context manager holding the config, provider, environment, metadata
        and optional learner. Use ``with`` or call ``runtime.close()``.

    Notes
    -----
    Reads verified profiles, constructs their cache when needed, and allocates
    JAX/device arrays. It does not train or write a run directory. This is a
    host operation, not a function to wrap in ``jit`` or ``vmap``.

    Examples
    --------
    After preparing and verifying the config's data package:

    >>> with sageflex.build_experiment(config, purpose='training') as runtime:
    ...     action_specs = runtime.environment.action_spec()
    """
    from sageflex.algorithms.api import build_environment_metadata
    from sageflex.algorithm_tools.configuration import snapshot_config

    config = snapshot_config(config)
    if purpose == "training" and config.training_device_ids is not None:
        from sageflex.env_tools.parallel import initialize_environment_collective
        initialize_environment_collective(config.training_device_ids)
    config_path = config_path or getattr(config, "config_source_path", None)
    resolved_config_path = None if config_path is None else Path(config_path).resolve()
    episode_provider = build_episode_provider(
        config, purpose=purpose, config_path=resolved_config_path,
        data_path=data_path, saved_split_episode_ids=saved_split_episode_ids,
        normalization_stats=normalization_stats,
    )
    env = build_environment(
        config,
        data_split="train" if purpose == "training" else "test",
        episode_provider=episode_provider,
    )
    environment_metadata = build_environment_metadata(env)
    learner = (
        config.algorithm.build_learner(config, env)
        if purpose == "training"
        else None
    )
    return ExperimentRuntime(
        config=config, config_path=resolved_config_path, purpose=purpose,
        algorithm_definition=config.algorithm, episode_provider=episode_provider,
        environment=env, environment_metadata=environment_metadata, learner=learner,
    )


def build_episode_provider(
    config: Any,
    *,
    purpose: RuntimePurpose,
    config_path: str | Path | None = None,
    data_path: str | PathLike[str] | None = None,
    normalization_stats: Mapping[str, Any] | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> BaseEpisodeProvider:
    """Build a profile reader without constructing an environment or learner.

    Arguments have the same meaning as in :func:`build_experiment`. The caller
    owns the reader and must call ``close()`` after use. Batches contain
    float32 source profiles with shape ``(B, source_count, episode_length)``;
    agent/device assignments stay in the reader's static ``profile_plan``.

    ``config.episode_provider_factory``, when set, constructs the reader from
    the same arguments. Use an importable module-level function so saved runs
    can rebuild it. A factory can call this function with a config whose
    factory is ``None`` to construct its underlying Grain reader.
    """
    config_path = config_path or getattr(config, "config_source_path", None)
    resolved_config_path = None if config_path is None else Path(config_path).resolve()
    from sageflex.data.profile_manifest import resolve_config_data_path

    if purpose == "evaluation":
        if data_path is None:
            raise ValueError("Evaluation requires an explicit data_path.")
        data_path = resolve_config_data_path(data_path, config_path=resolved_config_path)
    if purpose == "evaluation" and normalization_stats is None:
        training = build_episode_provider(config, purpose="training", config_path=config_path)
        try:
            normalization_stats = training.get_normalization_stats("train")
        finally:
            training.close()
    if config.episode_provider_factory is not None:
        return config.episode_provider_factory(
            config, purpose=purpose, config_path=resolved_config_path, data_path=data_path,
            saved_split_episode_ids=saved_split_episode_ids,
            normalization_stats=normalization_stats,
        )

    from sageflex.data.providers import GrainEpisodeProvider
    from sageflex.data.assignments import build_profile_requirements
    from sageflex.networks.profiles import build_network_profile_requirements

    profile_assignments = config.profile_assignments.copy()
    configured_data_path = (
        Path(data_path).expanduser().resolve()
        if data_path is not None
        else resolve_config_data_path(
            config.data_path,
            config_path=resolved_config_path,
        )
    )
    profile_assignments["path"] = str(configured_data_path)
    environment_class = config.environment
    agent_spec, device_specs = (
        environment_class.agent_spec,
        environment_class.device_specs,
    )
    profile_requirements = (
        *build_profile_requirements(
            config.agent_configs,
            device_specs,
            agent_spec,
        ),
        *build_network_profile_requirements(config, environment_class),
    )
    return GrainEpisodeProvider(
        verify=True,
        config_path=resolved_config_path,
        dt=config.dt,
        agent_configs=config.agent_configs,
        profile_requirements=profile_requirements,
        profile_assignments=profile_assignments,
        episode_length=config.episode_length,
        num_parallel_envs=(config.num_parallel_envs if purpose == "training" else 1),
        normalization_stats=normalization_stats,
        validation_fraction=config.validation_fraction,
        seed=config.training_episode_order_seed,
        allowed_splits=(
            ("train", "validation") if purpose == "training" else ("test",)
        ),
        data_storage=config.data_storage,
        saved_split_episode_ids=saved_split_episode_ids,
    )


def train(
    config: Any = None,
    *,
    config_path: str | None = None,
    resume_from: str | None = None,
    resume_options: Mapping[str, Any] | None = None,
) -> TrainingResult:
    """Train a policy and save its configuration, checkpoints and metrics.

    Parameters
    ----------
    config : dataclass, optional
        Editable experiment settings. Training takes an independent snapshot.
        Omit this argument to resume from a saved run.
    config_path : str, optional
        Config source path. Defaults to the path retained by ``load_config``.
    resume_from : str, optional
        Existing run directory with a resumable checkpoint. A policy file is
        insufficient. The saved configuration takes precedence over config.
    resume_options : mapping of str to object, optional
        Operational overrides when resuming, such as logging and tracking.
        Cannot change the algorithm, physical problem or training budget.
        See the checkpoint reference for the allowed fields.

    Returns
    -------
    training : TrainingResult
        ``run_directory`` locates the saved experiment; ``completed_updates``
        counts learner updates. ``metric_summary`` contains the last training
        metrics. ``aggregate`` gives the validation means at ``selected_step``
        using the same names as ``evaluate().aggregate``. It is None without
        validation. ``wall_time_seconds`` covers the current training segment.

    Notes
    -----
    Runs the host training loop, calls compiled learner updates, prints
    progress, and writes below the configured runs directory. Remote tracking
    is optional. The config's data must already be initialized and verified.
    This function itself is not JIT-compatible.

    Examples
    --------
    Run the short version of Tutorial 2.01 in an empty directory.

    >>> import sageflex
    >>> from sageflex.algorithms.ippo import IPPO
    >>> from sageflex.envs import HEMS
    >>> from sageflex.examples import three_site_dispatch
    >>> config = three_site_dispatch(HEMS, IPPO)
    >>> config.learning_rate = 0.001
    >>> config.training_updates = 2
    >>> config.num_parallel_envs = 4
    >>> training = sageflex.train(config)
    >>> training.completed_updates
    2
    """
    from sageflex.algorithm_tools.training import run_training

    return run_training(
        config,
        config_path=config_path,
        resume_from=resume_from,
        resume_options=resume_options,
    )


def evaluate(
    run_directory: str | PathLike[str],
    *,
    evaluation_seeds: tuple[int, ...] | None = None,
    mode: EvaluationMode = "independent",
    deterministic: bool = True,
    nominal_reset: bool = False,
    max_episodes: int | None = None,
    strict_source: bool = False,
    data_path: str | PathLike[str],
) -> EvaluationResult:
    """Evaluate a saved policy on a verified dataset using its training normalization.

    Parameters
    ----------
    run_directory : str or os.PathLike
        Complete run directory returned by ``train``, not a checkpoint file.
    evaluation_seeds : tuple of int, optional
        Reset/policy-sampling seeds. Defaults to the saved config's evaluation
        seed. Seeds do not change test-split membership.
    mode : {'independent', 'chronological_carry'}, default 'independent'
        Reset physical state for each episode, or carry it between adjacent
        test episodes within each seed. Carry mode requires contiguous data.
    deterministic : bool, default True
        Use deterministic action selection. ``False`` samples the saved
        policy using each evaluation seed.
    nominal_reset : bool, default False
        Use the environment's nominal physical initial state without random
        perturbation. Saved reports retain this choice for dispatch replay.
    strict_source : bool, default False
        Require an exact package fingerprint. By default, changes outside the
        selected implementations produce a warning and a source record.
    max_episodes : int, optional
        Positive limit on chronological test episodes per seed. ``None``
        traverses the complete test split.
    data_path : str or os.PathLike
        Verified evaluation package, relative to the project's ``data/``
        directory or absolute. The training package is also a valid choice.

    Returns
    -------
    evaluation : EvaluationResult
        Per-seed episodes and aggregate test KPIs. ``aggregate.episode_return_mean``
        is None for primal-dual policies. ``aggregate.economic_cost_mean``
        is mean physical cost per episode in GBP for the built-in grids.
        ``aggregate.normalized_constraint_violation_mean`` is mean episode
        violation magnitude, not the frequency of violating transitions.

    Notes
    -----
    Reads the run and data, reconstructs the environment, and writes an
    immutable report under ``evaluations/`` plus the latest ``evaluation.json``
    and test metrics. Saved source, dataset and policy identities are checked.
    The host workflow is not JIT-compatible; its numerical rollout is compiled.

    Examples
    --------
    Evaluate the run returned by :func:`sageflex.train`:

    >>> evaluation = sageflex.evaluate(
    ...     training.run_directory, data_path="winter", evaluation_seeds=(1001,), max_episodes=1,
    ... )
    """
    from sageflex.evaluation.runs import run_evaluation

    return run_evaluation(
        run_directory,
        evaluation_seeds=evaluation_seeds,
        mode=mode,
        deterministic=deterministic,
        nominal_reset=nominal_reset,
        max_episodes=max_episodes,
        strict_source=strict_source,
        data_path=data_path,
    )


def plot_dispatch(
    run_directory: str | PathLike[str],
    *,
    evaluation_seed: int | None = None,
    episode_index: int = 0,
    output_path: str | PathLike[str] | None = None,
    data_path: str | PathLike[str] | None = None,
) -> Path:
    """Replay an evaluated test episode and save a dispatch figure.

    Parameters
    ----------
    run_directory : str or os.PathLike
        Run with a completed independent evaluation of its selected policy.
    evaluation_seed : int, optional
        Seed in that evaluation. Defaults to its first recorded seed.
    episode_index : int, default 0
        Zero-based index within the test split, not a source trajectory ID.
    output_path : str or os.PathLike, optional
        PNG destination. Defaults to
        ``dispatch_test_seed<seed>_episode<index>.png`` in the run directory.
    data_path : str or os.PathLike, optional
        Relocated copy of the same verified dataset; defaults to its saved path.

    Returns
    -------
    figure_path : pathlib.Path
        Absolute path to the saved figure.

    Notes
    -----
    Replays the selected policy with the latest evaluation's deterministic
    setting. Power is interval-aligned in kW; physical state includes interval
    boundaries. Reads saved files and writes a figure on the host. It does not
    retrain or change policy selection. Carry-mode reports cannot be plotted
    by this function.

    Examples
    --------
    After :func:`sageflex.evaluate`:

    >>> figure_path = sageflex.plot_dispatch(
    ...     training.run_directory, evaluation_seed=1001, episode_index=0,
    ... )
    """
    from sageflex.evaluation.runs import plot_dispatch as _plot_dispatch

    return _plot_dispatch(
        run_directory,
        evaluation_seed=evaluation_seed,
        episode_index=episode_index,
        output_path=output_path,
        data_path=data_path,
    )


def plot_dispatches(
    run_directory: str | PathLike[str],
    *,
    episode_indices: Sequence[int],
    evaluation_seed: int | None = None,
    output_paths: Sequence[str | PathLike[str]] | None = None,
    data_path: str | PathLike[str] | None = None,
    agents: list[str] | None = None,
) -> tuple[Path, ...]:
    """Save several test dispatch figures with one experiment construction.

    Parameters
    ----------
    run_directory : str or os.PathLike
        Run with a completed independent evaluation.
    episode_indices : sequence of int
        Zero-based test-split indices to replay. Returned paths follow this
        order; numerical replay traverses episodes chronologically.
    evaluation_seed : int, optional
        Seed in the latest evaluation, defaulting to its first seed.
    output_paths : sequence of str or os.PathLike, optional
        One distinct destination per requested index. ``None`` uses the
        standard per-episode filenames in the run directory.
    data_path : str or os.PathLike, optional
        Relocated copy of the same verified dataset.
    agents : list of str, optional
        Agent names to show. ``None`` plots all agents; selection affects the
        figure only, not the physical replay.

    Returns
    -------
    figure_paths : tuple of pathlib.Path
        Absolute paths, one per requested episode in the supplied order.

    Notes
    -----
    Uses the same replay protocol and units as :func:`sageflex.plot_dispatch`.
    Builds the environment and policy once, then writes one figure per index.
    This host operation is not JIT-compatible.

    Examples
    --------
    Plot the first evaluated episode, selecting one agent:

    >>> figures = sageflex.plot_dispatches(
    ...     training.run_directory, episode_indices=(0,), agents=['home_0'],
    ... )
    """
    from sageflex.evaluation.runs import plot_dispatches as _plot_dispatches

    return _plot_dispatches(
        run_directory,
        episode_indices=episode_indices,
        evaluation_seed=evaluation_seed,
        output_paths=output_paths,
        data_path=data_path,
        agents=agents,
    )


def plot_network(
    network: Any, *, meter_types: Sequence[str] | None = None, ax: Axes | None = None
) -> Axes:
    """Draw a network or a DistNetEnv or TransDistNetEnv configuration.

    Use ``sageflex.plot_network(config)`` to show the configured site meters
    without loading profiles, building an experiment or solving a power flow.
    Pass meter types in agent order to distinguish them by marker shape.
    Supply ``ax`` to draw in an existing figure.
    """
    from sageflex.viz_tools import plot_network as draw

    return draw(network, meter_types=meter_types, ax=ax)


def plot_run_costs(run_directory: str | Path, save_path: str | Path | None = None) -> Path:
    """Plot training, validation and test costs for an evaluated run.

    Use a run with validation selection. Return the saved figure path.
    The default destination is ``learning.png`` in the run directory.
    """
    from sageflex.viz_tools import plot_run_costs as plot

    return plot(run_directory, save_path=save_path)


def animate_run(
    run_directory: str | Path,
    *,
    save_path: str | Path,
    data_path: str | PathLike[str] | None = None,
    evaluation_seed: int = 1001,
    episode_index: int = 0,
    nominal_reset: bool = False,
    topology: AnimationTopology | None = None,
    fps: int = 8,
    frame_stride: int = 1,
    dpi: int = 110,
    show: bool = False,
    peak_hours: tuple[float, float] | None = None,
) -> FuncAnimation:
    """Replay a saved policy deterministically and export one dispatch animation.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        Complete run with a selected inference policy and compatible source/data.
    save_path : str or pathlib.Path
        Output GIF or MP4 path. GIF uses Pillow. MP4 requires FFmpeg.
    data_path : str or os.PathLike, optional
        Verified dataset for the animation. If omitted, replay the latest evaluation dataset.
    evaluation_seed : int, default 1001
        Seed for an independent physical reset. Inference is deterministic.
    episode_index : int, default 0
        Zero-based index within the held-out test split.
    nominal_reset : bool, default False
        Use the nominal device states, as in ``evaluate(..., nominal_reset=True)``.
    topology : AnimationTopology, optional
        Explicit drawing layout. ``None`` uses built-in electrical topology
        where available, otherwise agent/device ownership.
    fps : int, default 8
        Animation frames per second, not the physical simulation timestep.
    frame_stride : int, default 1
        Display every nth frame. Recorded data and histories are not discarded.
    dpi : int, default 110
        Export resolution in dots per inch.
    show : bool, default False
        Display the Matplotlib figure interactively.
    peak_hours : tuple of float, optional
        Shade the indicated start and end hours on price and heat plots.

    Returns
    -------
    animation : matplotlib.animation.FuncAnimation
        Animation object; retain it for notebook display.

    Notes
    -----
    Panels follow the network and installed devices. Battery SOC is
    capacity-weighted. Indoor temperature is the mean across heat pumps.

    Reads the run/data, checks saved identities, replays physics and writes
    the animation on the host. Supply ``data_path`` before the first evaluation. This
    single episode is not an aggregate evaluation or a policy-selection step.
    Use ``sageflex.evaluate`` for test metrics across episodes and seeds.
    """
    from typing import cast

    from sageflex.algorithm_tools.artifacts import RunBundle
    from sageflex.envs import GridEnv
    from sageflex.evaluation.rollouts import iter_policy_rollouts
    from sageflex.evaluation.runs import load_selected_policy, open_evaluation_runtime
    from sageflex.networks.distribution import DistributionNetwork
    from sageflex.networks.transmission_distribution import (
        TransmissionDistributionNetwork,
    )
    from sageflex.viz_tools.animation import animate_rollout

    bundle = RunBundle.open(run_directory)
    with open_evaluation_runtime(bundle, data_path=data_path) as runtime:
        env = cast(GridEnv, runtime.environment)
        policy, _, _ = load_selected_policy(bundle, runtime)
        rollouts = iter_policy_rollouts(
            env,
            policy,
            evaluation_seed=evaluation_seed,
            episode_indices=(episode_index,),
            initial_state_arrays=(
                env.initial_state_arrays(use_random_perturbation=False)
                if nominal_reset else None
            ),
            deterministic=True,
            include_grid_telemetry=topology is None
            and isinstance(
                env.network,
                (DistributionNetwork, TransmissionDistributionNetwork),
            ),
        )
        return animate_rollout(
            env,
            next(rollouts),
            topology=topology,
            title=runtime.algorithm_definition.name.upper().replace("GRADMAP", "GradMAP"),
            peak_hours=peak_hours,
            save_path=save_path,
            fps=fps,
            frame_stride=frame_stride,
            dpi=dpi,
            show=show,
        )


def sweep(
    spec_path: str | PathLike[str] | SweepSpec,
    *,
    output_directory: str | PathLike[str] | None = None,
    final_evaluation: bool = True,
    test_data_path: str | PathLike[str] | None = None,
) -> SweepSelection:
    """Compare hyperparameter candidates using validation-selected runs.

    Parameters
    ----------
    spec_path : str, os.PathLike or SweepSpec
        Python file defining ``sweep``, or a ``SweepSpec`` from a notebook.
        Relative base config paths start at the file's directory for a file
        and at the working directory for an in-memory specification.
        The base config sets the validation objective in both cases.
    output_directory : str or os.PathLike, optional
        New directory in the base config's project. Relative paths start at
        the project root. Standalone notebooks use the working directory.
        The default is a timestamped directory under ``results/runs/``.
    final_evaluation : bool, default True
        After validation selects a candidate, train fresh final fits and
        evaluate them on test data. ``False`` stops after validation selection
        without opening the evaluation dataset.
    test_data_path : str or os.PathLike, optional
        Dataset used only for final evaluation. Required when ``final_evaluation=True``.
        Training and validation use the base configuration's ``data_path``.

    Returns
    -------
    selection : SweepSelection
        Selected settings and validation metrics. After final evaluation,
        ``selection.test`` gives the mean and population standard deviation of
        test costs across training seeds. ``selection.test.by_seed[seed]`` returns
        the same ``EvaluationResult`` type as ``sageflex.evaluate()`` for the
        policy trained with that seed.
        With ``final_evaluation=False``, ``selection.test`` is ``None``.

    Notes
    -----
    Executes Python config files, runs training/evaluation, and writes child
    run directories and selection records. Local scheduling can use one
    process per GPU as declared in the spec. Seed batching is configured
    separately with ``num_parallel_seeds``. This host workflow is not a JAX
    function. Test performance never changes the validation-selected candidate.

    Examples
    --------
    The maintained tutorial spec requires its verified HEMS data package:

    >>> selection = sageflex.sweep(
    ...     'docs/tutorials/examples/ippo_validation_sweep.py',
    ...     final_evaluation=False,
    ... )
    """
    from sageflex.algorithm_tools.sweeps import run_sweep_file

    return run_sweep_file(
        spec_path,
        output_directory=output_directory,
        final_evaluation=final_evaluation,
        test_data_path=test_data_path,
    )
