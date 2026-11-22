"""Score held-out days through SAGEflex and write the comparison table."""

from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.algorithm_tools.artifacts import RunBundle, write_json_document
from sageflex.evaluation.policy import FixedPolicy, evaluate_policy
from sageflex.evaluation.rollouts import iter_policy_records
from sageflex.evaluation.runs import load_selected_policy
from benchmarks.case_study_4.dispatch import dispatch_recorder, plot_dispatch


def write_table(scores, failures, output):
    rows = [
        ("Daily cost (GBP/day)", "economic_cost_mean"),
        ("Aggregate normalized violation", "normalized_constraint_violation_mean"),
    ]
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Metric & Naive & GradMAP \\",
        r"\midrule",
    ]
    for label, key in rows:
        format_spec = ",.2f" if key == "economic_cost_mean" else ".6f"
        entries = [
            format(scores[method][key], format_spec) for method in ("Naive", "GradMAP")
        ]
        lines.append(" & ".join([label, *entries]) + r" \\")
    for label, scope, key in (
        ("Voltage", "global_constraints", "voltage"),
        ("Battery process SoC", "agent_constraints", "soc_step"),
        ("Battery terminal SoC", "agent_constraints", "soc_end"),
        ("Temperature process", "agent_constraints", "temp_step"),
        ("Temperature terminal", "agent_constraints", "temp_end"),
        ("Generator ramp", "agent_constraints", "gen_ramp"),
    ):
        entries = [
            f"{scores[method][scope][key]['mean_episode_normalized_magnitude']:.6f}"
            for method in ("Naive", "GradMAP")
        ]
        lines.append(" & ".join([label, *entries]) + r" \\")
    counts = [
        f"{failures[method]}/{scores[method]['step_count']}"
        for method in ("Naive", "GradMAP")
    ]
    lines.extend(
        [
            " & ".join(["Power flow failures", *counts]) + r" \\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "held_out_metrics.tex"
    path.write_text("\n".join(lines))
    return path


def evaluate_run(run, output, days=(8, 17, 25)):
    """Use nominal independent resets for both policies on every held-out day."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = RunBundle.open(run)
    scores, failures, arrays = {}, {}, {}
    config = sageflex.load_config(bundle.path / "config.py")
    parameters = config.environment_options["environment_parameters"]
    # The published held-out replay uses native LU, with unchanged physics.
    replay_config = replace(
        config,
        environment_options={
            **config.environment_options,
            "environment_parameters": replace(
                parameters, distribution_linear_solver="native_lu"
            ),
        },
    )
    dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
    with sageflex.build_experiment(
        replay_config,
        purpose="evaluation",
        config_path=bundle.path / "config.py",
        data_path=dataset["local_path"],
        saved_split_episode_ids=dataset["split_episode_ids"],
    ) as runtime:
        config, env = runtime.config, runtime.environment
        policy, policy_path, policy_sha = load_selected_policy(bundle, runtime)
        initial = env.initial_state_arrays(use_random_perturbation=False)
        recorder, bin_counts = dispatch_recorder(env)
        counts = [
            len(env.device_indices_by_type[name])
            for name in ("battery", "heat_pump", "gen")
        ]
        episodes = partial(
            runtime.episode_provider.batches,
            split="test",
            batch_size=1,
            seed=config.evaluation_seed,
            shuffle=False,
            repeat=False,
        )
        policies = dict(
            Naive=FixedPolicy(
                jnp.zeros(env.num_action_components), runtime.environment_metadata
            ),
            GradMAP=policy,
        )
        for name, controller in policies.items():
            evaluated = evaluate_policy(
                env,
                controller,
                episodes,
                evaluation_seeds=(config.evaluation_seed,),
                initial_state_arrays=initial,
                deterministic=True,
                constraint_mode=config.constraint_mode,
                constraint_penalties=config.constraint_penalties,
            )
            scores[name] = asdict(evaluated.aggregate)
            failures[name] = sum(
                solver.failure_count for solver in evaluated.aggregate.solvers.values()
            )
            write_json_document(
                output / f"{name.lower()}-evaluation.json",
                dict(
                    evaluation=asdict(evaluated),
                    nominal_reset=True,
                    policy=str(policy_path) if name == "GradMAP" else "zero controls",
                    policy_sha256=policy_sha if name == "GradMAP" else None,
                ),
            )
            for day, records in iter_policy_records(
                env,
                controller,
                evaluation_seed=config.evaluation_seed,
                episode_indices=days,
                deterministic=True,
                initial_state_arrays=initial,
                include_grid_telemetry=True,
                record_step=recorder,
            ):
                np.savez_compressed(
                    output / f"day-{day:02d}-{name}.npz",
                    bin_counts=bin_counts,
                    **records,
                )
                arrays[f"day{day}_{name}_heatmap"] = records["power_fraction"].T
                for key in ("phase_voltage_min", "phase_voltage_max"):
                    arrays[f"day{day}_{name}_{key}"] = records[key]
    metrics = dict(
        test_scores=scores,
        network_failures=failures,
        training_solver=parameters.distribution_linear_solver,
        evaluation_solver="native_lu",
        dispatch_days={str(day): dict(control_counts=counts) for day in days},
    )
    write_json_document(output / "paper_metrics.json", metrics)
    np.savez_compressed(output / "paper_data.npz", **arrays)
    write_table(scores, failures, output)
    plot_dispatch(arrays, metrics, output)
    return metrics
