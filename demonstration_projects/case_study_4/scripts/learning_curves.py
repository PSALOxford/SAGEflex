"""Paired training cost and constraint curves from the recorded episode batches."""

from contextlib import closing
from functools import partial
import jax
import jax.numpy as jnp
from sageflex.algorithm_tools.artifacts import read_metrics
from sageflex.algorithm_tools.rollout import episode_gradient_keys, slice_episode_step
from sageflex.evaluation.rollouts import scan_policy_episode
from sageflex.evaluation.policy import FixedPolicy

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def save_plot(figure, output, name):
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=300)
    plt.close(figure)


def plot_learning(arrays, output):
    from visualisation.paper_style import STYLE

    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(
        3, 2, figsize=(5.5, 4.6), sharex="col", sharey="row", layout="constrained"
    )
    # CS4 sums violations scaled by the voltage half-band and episode length.
    # Multiplying by the half-band recovers the mean physical excess per step.
    voltage_violation_pu = arrays["training_voltage"] * ((1.1 - 0.9) / 2)
    # Each published episode contains 96 physical environment steps.
    for col, (key, label, scale) in enumerate(
        (
            ("environment_episodes", "Env steps", 96),
            ("training_wall_hours", "Training wall-clock time (h)", 1),
        )
    ):
        x = arrays[key] * scale
        axes[0, col].plot(x, arrays["cost_difference"], color="#438779", lw=0.7)
        axes[0, col].axhline(0, color=".5", lw=0.5)
        axes[1, col].plot(x, voltage_violation_pu, color="#438779", lw=0.7)
        axes[2, col].plot(
            x, arrays["training_soc_end"], color="#438779", lw=0.7, label="Battery SoC"
        )
        axes[2, col].plot(
            x, arrays["training_temp_end"], color="#a6576c", lw=0.7, label="Temperature"
        )
        axes[2, col].set_xlabel(label)
    axes[2, 0].ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    axes[0, 0].set_ylabel("Cost difference\n(GBP/day)")
    axes[1, 0].set_ylabel("Mean voltage\nviolation (pu)")
    axes[2, 0].set_ylabel("End-state violation\n(normalized)")
    axes[2, 1].legend(frameon=False)
    if output is None:
        return fig
    save_plot(fig, output, "arc_gradmap_training")


def record_naive(previous, current, time_step, actions, telemetry):
    return dict(
        cost=jnp.sum(time_step.costs.raw_agent) + time_step.costs.raw_global_extra,
        converged=telemetry["network_solver_converged"],
        residual=telemetry["network_solver_residual"],
        terminated=time_step.terminated,
        truncated=time_step.truncated,
    )


def naive_episode(episode, *, env, policy):
    profiles, reset_key, step_keys = episode
    state, time_step = env.reset_env(reset_key, slice_episode_step(profiles, 0))
    _, (active, records) = scan_policy_episode(
        env,
        policy,
        state,
        time_step,
        (),
        reset_key,
        reset_key,
        profiles,
        deterministic=True,
        record_step=record_naive,
        environment_step_keys=step_keys,
    )
    records["active"] = active
    records["cost"] = jnp.where(active, records["cost"], 0.0)
    return jnp.sum(records["cost"]).astype(jnp.float32), records


def naive_batch(profiles, reset_keys, step_keys, *, env, parallel_envs):
    policy = FixedPolicy(jnp.zeros(env.num_action_components, dtype=jnp.float32), None)
    costs, records = jax.lax.map(
        partial(naive_episode, env=env, policy=policy),
        (profiles, reset_keys, jnp.moveaxis(step_keys, 0, 1)),
        batch_size=parallel_envs,
    )
    return jnp.mean(costs, dtype=jnp.float32), costs, records


def measure_paired_training(
    run, output, *, parallel_envs=1, update_indices=None
):
    """Replay training episodes with their recorded IDs and keys on a single worker."""
    from sageflex import build_environment, build_episode_provider
    from sageflex.algorithm_tools.artifacts import RunBundle, _portable_dataset_document, fingerprint_json
    from sageflex.algorithm_tools.configuration import load_config
    from sageflex.algorithm_tools.provenance import dataset_provenance

    bundle = RunBundle.open(run)
    config = load_config(bundle.path / "config.py", recorded_files=bundle.project_files)
    dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
    with closing(build_episode_provider(
        config, purpose="training", data_path=dataset["local_path"],
        saved_split_episode_ids=dataset["split_episode_ids"],
    )) as provider:
        actual = dataset_provenance(provider).to_document()
        if fingerprint_json(_portable_dataset_document(actual)) != bundle.identity.dataset_fingerprint:
            raise ValueError("Paired replay requires the recorded training dataset.")
        env = build_environment(config, data_split="train", episode_provider=provider)
        _measure_batches(env, provider, bundle, output, parallel_envs, update_indices)


def _measure_batches(env, provider, bundle, output, parallel_envs, update_indices):
    positions = {
        source: index
        for index, source in enumerate(provider.get_split_episode_ids("train"))
    }
    # A chunk mean is not the cost of its last individual update.
    train_metrics = {}
    previous_step = 0
    for row in read_metrics(bundle.path / "metrics.jsonl"):
        if row.kind == "train":
            if row.step - previous_step == 1:
                train_metrics[row.step] = row.metrics
            previous_step = row.step
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    replay = jax.jit(
        partial(naive_batch, env=env, parallel_envs=parallel_envs)
    )

    paths = sorted((bundle.path / "episode_batches").glob("*.json"))
    if not paths:
        raise ValueError(
            "Training requires record_episode_batches=True for paired replay."
        )
    if update_indices is not None:
        paths = [path for path in paths if int(path.stem) in update_indices]
    with (output / "updates.jsonl").open("w") as stream:
        for path in paths:
            recorded = json.loads(path.read_text())
            assert recorded["key_rule"] == "episode_gradient_keys-v1"
            assert (
                recorded["dataset_fingerprint"] == bundle.identity.dataset_fingerprint
            )
            source_ids = recorded["source_block_ids"]
            profiles = [
                provider.get_episode(split="train", index=positions[source]).profiles
                for source in source_ids
            ]
            profiles = jax.tree.map(lambda *arrays: jnp.stack(arrays), *profiles)
            parent = jax.random.wrap_key_data(
                jnp.asarray(recorded["key_data"], dtype=jnp.uint32),
                impl=recorded["key_impl"],
            )
            _, reset_keys, step_keys, _ = episode_gradient_keys(
                parent, len(source_ids), recorded["episode_length"]
            )
            mean, costs, records = replay(profiles, reset_keys, step_keys)
            active = np.asarray(records["active"])
            # A partial trajectory is not a full-day cost baseline.
            assert np.all(active.sum(axis=1) == recorded["episode_length"])
            assert np.all(~active | np.asarray(records["converged"]))
            assert np.isfinite(costs).all()
            row = dict(
                update=recorded["update"],
                algorithm=bundle.identity.algorithm,
                source_block_ids=source_ids,
                naive_cost=float(mean),
                episode_costs=np.asarray(costs).tolist(),
                training_episode_completeness="not_established",
            )
            metrics = train_metrics.get(row["update"])
            if metrics is not None:
                row["training_cost"] = metrics["cost"]
                # In these fixed-horizon CS4 environments, zero rejection
                # proves that all physics rollouts completed.
                # Nonzero rejection may also mean a failed derivative, so it
                # cannot establish whether the reported cost covers full days.
                if metrics.get("rejected_environment_gradient_fraction") == 0.0:
                    row["training_episode_completeness"] = "complete"
                    row["cost_difference"] = row["training_cost"] - row["naive_cost"]
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


def learning_arrays(run, baseline):
    """Join native update metrics to their exact episode-matched naive costs."""
    training = [
        row
        for row in read_metrics(Path(run) / "metrics.jsonl")
        if row.kind == "train" and row.step > 0
    ]
    paired = {
        row["update"]: row
        for row in (
            json.loads(line)
            for line in (Path(baseline) / "updates.jsonl").read_text().splitlines()
        )
    }
    return dict(
        environment_episodes=np.asarray([row.sample_count for row in training]) / 96,
        training_wall_hours=np.cumsum([row.wall_time_seconds for row in training])
        / 3600,
        cost_difference=np.asarray(
            [paired[row.step].get("cost_difference", np.nan) for row in training]
        ),
        training_voltage=np.asarray([row.metrics["vio_voltage"] for row in training]),
        training_soc_end=np.asarray([row.metrics["vio_soc_end"] for row in training]),
        training_temp_end=np.asarray([row.metrics["vio_temp_end"] for row in training]),
    )
