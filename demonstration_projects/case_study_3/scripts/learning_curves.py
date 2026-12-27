"""Train one declared CS3 configuration and evaluate its saved selected policy."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

import sageflex


METHOD_STYLES = {
    "ippo": ("IPPO", "#8295a5", "o"),
    "mappo": ("MAPPO", "#527caa", "^"),
    "qmix": ("QMIX", "#b18462", "s"),
    "gradma": ("GradMA", "#9b5265", "p"),
    "gradmap": ("GradMAP", "#438575", "D"),
}
TITLES = {"hems": "HEMS", "distnet": "IEEE123", "coupled": "IEEE123 + case14"}


def validation_curves(records, output, *, clock):
    """Sum distinct saved windows for the explicitly labeled recorded-work clock."""
    import matplotlib.pyplot as plt
    from visualisation.paper_style import STYLE, save_figure

    environments = [
        name
        for name in TITLES
        if any(row["environment"] == name for row in records)
    ]
    methods = {row["method"] for row in records}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            2,
            len(environments),
            figsize=(5.5, 4.0),
            sharex="col",
            squeeze=False,
            layout="constrained",
        )
        for column, environment in enumerate(environments):
            for method, (label, colour, marker) in METHOD_STYLES.items():
                if method not in methods:
                    continue
                seed_curves = []
                for seed in (42, 43, 44):
                    selected = sorted(
                        [
                            row
                            for row in records
                            if row["environment"] == environment
                            and row["method"] == method
                            and row["training_seed"] == seed
                        ],
                        key=lambda row: row["record_index"],
                    )
                    elapsed = 0.0
                    training_samples = 0
                    points = []
                    for row in selected:
                        record = row["record"]
                        if record["split"] == "test":
                            continue
                        elapsed += record["wall_time_seconds"]
                        if record["split"] == "train":
                            training_samples = record["sample_count"]
                        if record["split"] == "validation":
                            points.append(
                                (
                                    elapsed if clock else training_samples,
                                    record["metrics"]["economic_cost_mean"],
                                    record["metrics"][
                                        "normalized_constraint_violation_mean"
                                    ],
                                )
                            )
                    seed_curves.append(points)
                trajectories = np.asarray(seed_curves)
                mean = trajectories.mean(axis=0)
                spread = trajectories.std(axis=0, ddof=1)
                for row in range(2):
                    axis = axes[row, column]
                    axis.plot(
                        mean[:, 0],
                        mean[:, row + 1],
                        color=colour,
                        marker=marker,
                        linewidth=1.1,
                        markersize=3.0,
                        label=label,
                    )
                    axis.fill_between(
                        mean[:, 0],
                        mean[:, row + 1] - spread[:, row + 1],
                        mean[:, row + 1] + spread[:, row + 1],
                        color=colour,
                        alpha=0.13,
                        linewidth=0.0,
                    )
            axes[0, column].set_title(TITLES[environment])
            axes[1, column].set_xlabel(
                "Recorded work time (s)" if clock else "Env steps"
            )
            for row in range(2):
                axes[row, column].text(
                    0.0,
                    1.02,
                    f"({chr(97+row*len(environments)+column)})",
                    transform=axes[row, column].transAxes,
                    fontweight="bold",
                )
                axes[row, column].tick_params(direction="out", length=3)
                if not clock:
                    axes[row, column].ticklabel_format(
                        axis="x", style="sci", scilimits=(0, 0)
                    )
        axes[0, 0].set_ylabel("Validation cost (GBP/day)")
        axes[1, 0].set_ylabel("Normalized violation sum")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="outside upper center", ncol=min(4, len(labels)), frameon=False
        )
        save_figure(
            figure, output, "validation_clock" if clock else "validation_samples"
        )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment", choices=("hems", "distnet", "coupled"), required=True
    )
    parser.add_argument("--method", choices=tuple(METHOD_STYLES), required=True)
    parser.add_argument("--network", default="ieee123")
    parser.add_argument("--agents", type=int, default=96)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--capacity-scale", type=float, default=1.0)
    parser.add_argument("--data-path", default="policy_gallery/train")
    parser.add_argument("--test-data-path", default="policy_gallery/test")
    parser.add_argument(
        "--training-only",
        action="store_true",
        help="Validation-only tuning trial; do not access the test split.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.absolute()
    args.output.mkdir(parents=True)
    options = {
        key: getattr(args, key)
        for key in (
            "environment",
            "method",
            "network",
            "agents",
            "batch",
            "steps",
            "updates",
            "seed",
            "learning_rate",
            "solver",
            "capacity_scale",
            "data_path",
        )
    }
    options["runs_directory"] = str(args.output / "runs")
    config_path = args.output / "config.py"
    config_path.write_text(
        "from conf.config import learning_config\n\n"
        "config = learning_config(**" + repr(options) + ")\n"
    )
    config = sageflex.load_config(config_path)
    start = time.perf_counter()
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "training",
        "arguments": vars(args) | {"output": str(args.output)},
        "config": str(config_path),
    }
    report_path = args.output / "result.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    training = sageflex.train(config, config_path=str(config_path))
    assert training.completed_updates == args.updates and not training.interrupted
    report.update(
        phase="evaluation",
        run_directory=str(training.run_directory),
        completed_updates=training.completed_updates,
        train_workflow_seconds=time.perf_counter() - start,
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if not args.training_only:
        # Evaluation reconstructs the environment and reloads the saved policy.
        sageflex.evaluate(
            training.run_directory, data_path=args.test_data_path,
            evaluation_seeds=(config.evaluation_seed,),
            mode="independent",
            max_episodes=None,
        )
    report.update(
        phase="complete",
        total_workflow_seconds=time.perf_counter() - start,
        test_evaluated=not args.training_only,
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
