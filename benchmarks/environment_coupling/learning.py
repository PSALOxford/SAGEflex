"""Matched training and validation curves for the three environments."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ENVIRONMENTS = ("hems", "distribution", "coupled")
TITLES = ("HEMS", "DistNetEnv", "TransDistNetEnv")
COLORS = ("#438679", "#507FAF", "#AE5068")
BATTERIES = (0, 3, 6)


def save(figure, output, name):
    for extension in ("pdf", "png"):
        figure.savefig(
            output / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    plt.close(figure)


def plot_learning(output):
    from benchmarks.paper_style import STYLE

    plt.rcParams.update(STYLE)
    summary = json.loads((output / "measurements.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.3), layout="constrained")
    for column, (environment, title) in enumerate(zip(ENVIRONMENTS, TITLES)):
        points = summary[f"{environment}_limited"]["learning"]
        for split, color, style in (
            ("train", COLORS[1], "-"),
            ("evaluation", COLORS[2], "--o"),
        ):
            # Step zero's training record is a discarded warm-up update, not an initial-policy rollout.
            selected = [
                p
                for p in points
                if p["kind"] == split and (split != "train" or p["step"] > 0)
            ]
            for row, key in enumerate(
                (
                    "cost" if split == "train" else "economic_cost_mean",
                    "normalized_constraint_violation_mean",
                )
            ):
                updates = [p["step"] for p in selected]
                values = np.asarray([p["metrics"][key] for p in selected])
                if split == "train":
                    # Each plotted point ends a complete five-update window.
                    values = np.convolve(values, np.ones(5) / 5, mode="valid")
                    updates = updates[4:]
                axes[row, column].plot(
                    updates,
                    values,
                    style,
                    color=color,
                    markersize=2.5,
                    label="Training" if split == "train" else "Validation",
                )
        axes[0, column].set_title(title)
        for row in range(2):
            axes[row, column].axvline(
                summary[f"{environment}_limited"]["selection"]["step"],
                color="#999999",
                linewidth=0.7,
                linestyle=":",
            )
            axes[row, column].set(xlabel="Learner update", xticks=(0, 150, 300))
            axes[row, column].grid(alpha=0.15)
    axes[0, 0].set_ylabel("Cost (GBP/day)")
    axes[1, 0].set_ylabel("Normalized violation")
    axes[0, 0].legend(frameon=False)
    save(fig, output, "learning")


def train_experiments(output, environments=ENVIRONMENTS):
    """Train both penalty settings with identical episode keys and budgets."""
    import sageflex
    from benchmarks.environment_coupling.run import experiment

    output.mkdir(parents=True, exist_ok=True)
    for environment in environments:
        for constrained in (True, False):
            settings = experiment(environment, constrained)
            name = settings["run_name"]
            config_path = output / f"{name}.py"
            config_path.write_text(
                "from benchmarks.environment_coupling.run import experiment\n"
                f"config = experiment({environment!r}, constrained={constrained!r})\n"
                f"config['runs_directory'] = {str((output / 'runs').resolve())!r}\n"
            )
            training = sageflex.train(
                sageflex.load_config(config_path), config_path=config_path
            )
            (output / f"{name}.json").write_text(
                json.dumps({"run_directory": str(training.run_directory.resolve())}) + "\n"
            )
            print("Run:", training.run_directory, flush=True)
