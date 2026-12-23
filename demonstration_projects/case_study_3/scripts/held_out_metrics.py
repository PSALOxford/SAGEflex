"""Collect the paired three-seed test results and render the paper table."""

import json
from pathlib import Path
import numpy as np
from contextlib import closing
from functools import partial
import hashlib
import jax
import jax.numpy as jnp
import sageflex
from sageflex.algorithm_tools.provenance import (
    capture_runtime_provenance,
    to_json_value,
)
from sageflex.algorithm_tools.rollout import episode_gradient_keys
from sageflex.algorithms.gradmap import GradMAPLearner


ENVIRONMENTS = ("hems", "distnet", "coupled")
METHODS = ("ippo", "mappo", "qmix", "gradma", "gradmap")


def collect_results(campaign, output):
    """Read native run artifacts after validation-only parameter selection."""
    output.mkdir(parents=True, exist_ok=True)
    completed = json.loads((campaign / "completed.json").read_text())
    curves, trials, summary = [], [], []
    for trial in completed:
        workflow = json.loads((Path(trial["directory"]) / "result.json").read_text())
        run = Path(workflow["run_directory"])
        timing = json.loads((run / "metadata.json").read_text())["details"]
        records = [
            json.loads(line)
            for line in (run / "metrics.jsonl").read_text().splitlines()
        ]
        for index, record in enumerate(records):
            curves.append(
                dict(
                    environment=trial["environment"],
                    method=trial["method"],
                    training_seed=trial["seed"],
                    record_index=index,
                    record=record,
                )
            )
        test = next(record for record in reversed(records) if record["split"] == "test")
        trials.append(
            dict(
                environment=trial["environment"],
                method=trial["method"],
                seed=trial["seed"],
                selected_step=trial["selection"]["step"],
                learning_rate=trial["learning_rate"],
                test_cost=test["metrics"]["economic_cost_mean"],
                test_constraint=test["metrics"]["normalized_constraint_violation_mean"],
                test_return=test["metrics"]["episode_return_mean"],
                process_wall_seconds=trial["seconds"],
                workflow_seconds=workflow["total_workflow_seconds"],
                train_workflow_seconds=workflow["train_workflow_seconds"],
                compile_warmup_seconds=timing["compile_seconds"],
                learner_seconds=timing["learner_seconds"],
                validation_seconds=timing["validation_seconds_including_compile"],
            )
        )
    for environment in ENVIRONMENTS:
        for method in METHODS:
            if not any(
                trial["environment"] == environment and trial["method"] == method
                for trial in trials
            ):
                continue
            selected = sorted(
                (
                    trial
                    for trial in trials
                    if trial["environment"] == environment and trial["method"] == method
                ),
                key=lambda trial: trial["seed"],
            )
            statistics = dict(
                environment=environment,
                method=method,
                seeds=[trial["seed"] for trial in selected],
                selected_steps=[trial["selected_step"] for trial in selected],
            )
            for metric in (
                "test_cost",
                "test_constraint",
                "test_return",
                "process_wall_seconds",
                "workflow_seconds",
                "train_workflow_seconds",
                "compile_warmup_seconds",
                "learner_seconds",
                "validation_seconds",
            ):
                samples = np.asarray([trial[metric] for trial in selected])
                statistics[metric] = dict(
                    values=samples.tolist(),
                    n=len(samples),
                    mean=float(samples.mean()),
                    sample_std=float(samples.std(ddof=1)),
                    minimum=float(samples.min()),
                    maximum=float(samples.max()),
                )
            summary.append(statistics)
    for name, records in (
        ("curves", curves),
        ("formal_summary", summary),
        ("formal_trials", trials),
    ):
        (output / f"{name}.json").write_text(json.dumps(records, indent=2) + "\n")
    return summary


def write_table(summary, output):
    """Compute cost reduction against the same-seed selected IPPO policy."""
    labels = ("IPPO", "MAPPO", "QMIX", "GradMA", "GradMAP")
    environments = [
        name
        for name in ENVIRONMENTS
        if any(row["environment"] == name for row in summary)
    ]
    methods = {row["method"] for row in summary}
    rows = []
    for method, label in zip(METHODS, labels, strict=True):
        if method not in methods:
            continue
        cells = [label]
        for environment in environments:
            baseline = next(
                row
                for row in summary
                if row["environment"] == environment and row["method"] == "ippo"
            )
            selected = next(
                row
                for row in summary
                if row["environment"] == environment and row["method"] == method
            )
            baseline_by_seed = dict(
                zip(baseline["seeds"], baseline["test_cost"]["values"], strict=True)
            )
            reductions = [
                100 * (1 - cost / baseline_by_seed[seed])
                for seed, cost in zip(
                    selected["seeds"], selected["test_cost"]["values"], strict=True
                )
            ]
            cells.append(
                f"{np.mean(reductions):.2f}\\% / {selected['test_constraint']['mean']:.4f}"
            )
        rows.append(" & ".join(cells) + r" \\")
    table = "\n".join(
        [
            r"\begin{tabular}{l" + "r" * len(environments) + "}",
            r"\toprule",
            "Method & "
            + " & ".join(
                dict(hems="HEMS", distnet="DistNetEnv", coupled="TransDistNetEnv")[name]
                for name in environments
            )
            + r" \\",
            " & " + " & ".join("Reduction / V" for _ in environments) + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    (output / "test_metrics.tex").write_text(table)
    print(table)
    return table


EPSILONS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)


def parameter_direction(random, leaves, structure):
    samples = [random.normal(size=leaf.shape).astype(np.float32) for leaf in leaves]
    norm = np.sqrt(sum(np.sum(sample.astype(np.float64) ** 2) for sample in samples))
    return jax.tree.unflatten(
        structure,
        [
            jnp.asarray(sample / norm, dtype=leaf.dtype)
            for sample, leaf in zip(samples, leaves, strict=True)
        ],
    )


def perturbation_norm(perturbed, parameters):
    return np.sqrt(
        sum(
            np.sum(
                (
                    np.asarray(after, dtype=np.float64)
                    - np.asarray(before, dtype=np.float64)
                )
                ** 2
            )
            for after, before in zip(
                jax.tree.leaves(perturbed), jax.tree.leaves(parameters), strict=True
            )
        )
    )


def check_surrogate(config_path, output):
    output.mkdir(parents=True)
    config = sageflex.load_config(config_path)
    with closing(
        sageflex.build_episode_provider(
            config,
            purpose="training",
            config_path=config_path,
        )
    ) as provider:
        env = sageflex.build_environment(
            config, data_split="train", episode_provider=provider
        )
        # The diagnostic targets the implementation's fixed-cache loss.
        learner = GradMAPLearner(config, env)
        state = learner.initialize(jax.random.PRNGKey(config.seed))
        iterator = provider.batches(
            split="train",
            batch_size=config.num_parallel_envs,
            seed=config.training_episode_order_seed,
            shuffle=True,
            repeat=False,
        )
        try:
            batch = next(iterator)
        finally:
            iterator.close()
        _, reset_keys, step_keys, noise_rng = episode_gradient_keys(
            state.rng,
            config.num_parallel_envs,
            env.episode_length,
        )
        noise = learner._noise_by_group(noise_rng)
        trajectory = jax.block_until_ready(
            jax.jit(learner._collect_policy_trajectory)(
                state.params, batch.profiles, reset_keys, step_keys, noise
            )
        )
        # This fixed-penalty audit keeps the raw physical derivative and probe.
        weights = jnp.asarray(
            [
                config.constraint_penalties[name]
                for name in learner.all_constraint_names
            ],
            dtype=jnp.float32,
        )
        ((physical_loss, physical_metrics), (cached_gradient, anomaly)) = (
            jax.block_until_ready(
                jax.jit(
                    jax.value_and_grad(
                        learner._environment_objective, argnums=(0, 5), has_aux=True
                    )
                )(
                    trajectory.raw_actions,
                    batch.profiles,
                    reset_keys,
                    step_keys,
                    weights,
                    jnp.float32(0.0),
                )
            )
        )
        valid_environment = physical_metrics.all_network_steps_converged
        raw_gradient_finite = all(
            np.isfinite(leaf).all() for leaf in jax.tree.leaves(cached_gradient)
        )

        surrogate = partial(
            learner._proximal_surrogate_loss,
            trajectory=trajectory,
            action_gradients=cached_gradient,
            valid_environment=valid_environment,
            proximal_coefficient=state.proximal_coefficient,
        )

        random = np.random.default_rng(620)
        leaves, structure = jax.tree.flatten(state.params)

        displacement = parameter_direction(random, leaves, structure)
        parameters = jax.tree.map(
            lambda anchor, delta: anchor + jnp.float32(0.01) * delta,
            state.params,
            displacement,
        )
        (nominal, _), gradient = jax.block_until_ready(
            jax.jit(jax.value_and_grad(surrogate, has_aux=True))(parameters)
        )
        forward = jax.jit(surrogate)
        directions = [parameter_direction(random, leaves, structure) for _ in range(3)]
        rows = []
        for index, tangent in enumerate(directions):
            ad = sum(
                float(
                    np.sum(
                        np.asarray(g, dtype=np.float64)
                        * np.asarray(d, dtype=np.float64)
                    )
                )
                for g, d in zip(
                    jax.tree.leaves(gradient), jax.tree.leaves(tangent), strict=True
                )
            )
            for epsilon in EPSILONS:
                plus = jax.tree.map(
                    lambda parameter, delta: parameter + jnp.float32(epsilon) * delta,
                    parameters,
                    tangent,
                )
                minus = jax.tree.map(
                    lambda parameter, delta: parameter - jnp.float32(epsilon) * delta,
                    parameters,
                    tangent,
                )
                (positive, _), (negative, _) = jax.block_until_ready(
                    (forward(plus), forward(minus))
                )
                fd = (float(positive) - float(negative)) / (2 * epsilon)
                rows.append(
                    dict(
                        direction=index,
                        epsilon=epsilon,
                        AD=ad,
                        FD=fd,
                        signed_difference=ad - fd,
                        absolute_difference=abs(ad - fd),
                        relative_difference=(
                            abs(ad - fd) / max(abs(ad), abs(fd)) if ad or fd else 0.0
                        ),
                        nominal=float(nominal),
                        positive=float(positive),
                        negative=float(negative),
                        actual_positive_perturbation_norm=float(
                            perturbation_norm(plus, parameters)
                        ),
                        actual_negative_perturbation_norm=float(
                            perturbation_norm(minus, parameters)
                        ),
                    )
                )
        frozen = (
            state.params,
            parameters,
            trajectory,
            cached_gradient,
            gradient,
            directions,
            reset_keys,
            step_keys,
            batch.profiles,
        )
        leaves_with_paths, _ = jax.tree_util.tree_flatten_with_path(frozen)
        np.savez(
            output / "arrays.npz",
            **{
                f"frozen_{index}": np.asarray(leaf)
                for index, (_, leaf) in enumerate(leaves_with_paths)
            },
        )
        report = dict(
            scope="Fixed-cache GradMAP surrogate parameter derivative; not a closed-loop physical-gradient certificate.",
            physical_loss=float(physical_loss),
            raw_environment_gradient_finite=raw_gradient_finite,
            nominal_network_steps_converged=bool(np.all(valid_environment)),
            adjoint_probe_cotangent=float(anomaly),
            surrogate_gradient_finite=all(
                np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradient)
            ),
            anchor_displacement_norm=0.01,
            valid_agent_steps=int(np.sum(trajectory.valid)) * learner.num_agents,
            frozen_contents="Anchor, displaced parameters, trajectory, raw physical derivative, surrogate derivative, directions, RNG keys and profiles; numbered JAX tree leaves.",
            frozen_leaves=[
                dict(
                    key=f"frozen_{index}",
                    path=jax.tree_util.keystr(path),
                    shape=list(leaf.shape),
                    dtype=str(leaf.dtype),
                )
                for index, (path, leaf) in enumerate(leaves_with_paths)
            ],
            source_block_ids=[m.source_block_id for m in batch.metadata],
            arithmetic="Production float32 parameters and loss; float64 host directional dot and central subtraction.",
            configuration_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
            benchmark_source_sha256=hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            project_local_source_sha256=dict(config._loaded_source_hashes),
            arrays_sha256=hashlib.sha256(
                (output / "arrays.npz").read_bytes()
            ).hexdigest(),
            runtime=capture_runtime_provenance(),
            rows=rows,
        )
        (output / "result.json").write_text(
            json.dumps(to_json_value(report), indent=2, allow_nan=False) + "\n"
        )
