"""Save explicit GradMAP benchmark checkpoints with the public artifact format."""

import hashlib
from pathlib import Path
import time

import jax

from sageflex.algorithm_tools.artifacts import (
    CheckpointRecord, RunIdentity, RunnerCounters, environment_metadata_document,
    execution_source_fingerprint, fingerprint_json, prune_resume_checkpoints,
    save_checkpoint,
)
from sageflex.algorithm_tools.provenance import (
    capture_source_provenance, normalization_provenance, to_json_value,
)


def checkpoint_identity(config, runtime, *, entry, source_hashes, config_paths):
    """Bind the frozen scientific sources, physical configuration and training data."""
    source, _, _ = capture_source_provenance(Path.cwd(), {
        "benchmark.entry": entry,
        "benchmark.checkpoint": save_training_checkpoint,
        "environment.type": type(runtime.environment),
    }, config_path=config_paths[-1])
    normalization = normalization_provenance(runtime.episode_provider)
    metadata = environment_metadata_document(runtime.environment_metadata)
    configuration = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in config_paths}
    configuration["physical_parameters"] = runtime.environment.environment_parameters
    configuration["jax_x64"] = jax.config.x64_enabled
    configuration["matmul_precision"] = jax.config.jax_default_matmul_precision
    benchmark_root = Path(__file__).resolve().parents[1]
    benchmark_paths = sorted((benchmark_root / "case_study_4").glob("*.py"))
    benchmark_sources = {str(path.resolve().relative_to(benchmark_root)):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in benchmark_paths}
    benchmark_sources.update(source_hashes)
    identity = RunIdentity(
        algorithm=config.algorithm.name,
        environment_fingerprint=fingerprint_json(metadata),
        shape_fingerprint=fingerprint_json({
            "B": config.num_parallel_envs, "E": config.episode_batch_size,
            "T": config.steps_per_environment_per_update,
        }),
        source_fingerprint=fingerprint_json({
            "sageflex": execution_source_fingerprint(source.to_document()),
            "benchmark_sources": benchmark_sources,
        }),
        dataset_fingerprint=runtime.episode_provider.dataset_identity.content_sha256,
        normalization_fingerprint=fingerprint_json(normalization.to_document()),
        config_fingerprint=fingerprint_json(to_json_value(configuration)),
    )
    return identity, normalization


def save_training_checkpoint(directory, learner, state, iterator, identity, normalization,
                             *, episode_length, episode_batch):
    """Atomically save complete learner state paired with the next episode schedule."""
    directory = Path(directory)
    (directory / "checkpoints").mkdir(exist_ok=True)
    started = time.perf_counter()
    host_state = jax.device_get(state)
    completed = int(host_state.update_count)
    checkpoint = CheckpointRecord(
        identity=identity,
        learner_bytes=learner.serialize_state(host_state),
        runner=RunnerCounters(update_count=completed,
            sample_count=completed * episode_length * episode_batch,
            chunk_count=completed, schedules={"episode_batch": episode_batch}),
        episode_schedule=iterator.snapshot(), normalization=normalization,
    )
    path = directory / "checkpoints" / f"resume_{completed:08d}.msgpack"
    save_checkpoint(path, checkpoint)
    # Publish the new complete checkpoint before removing older owned files.
    prune_resume_checkpoints(directory, identity, keep=2)
    return dict(path=str(path), update=completed, bytes=path.stat().st_size,
                seconds=time.perf_counter()-started)
