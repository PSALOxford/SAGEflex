"""Manual TransDistNet primal-dual MAPPO constraint comparison.

Run from the repository root:
    uv run python tests/manual/run_trans_distnet_constraint_training.py
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import fields
import importlib.util
import time
from pathlib import Path

import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from sageflex import build_environment
from sageflex.algorithms.mappo import (
    PRDL_MAPPO,
    PrimalDualTrainingConfig as TrainingConfig,
)
from sageflex.data.providers import BaseEpisodeProvider, GrainEpisodeProvider
from sageflex.devices import DEVICE_SPECS
from sageflex.data.assignments import build_profile_requirements


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG_PATH = REPO_ROOT / "tests/configs/trans_distnet/prdl_mappo.py"


def load_base_config() -> dict:
    spec = importlib.util.spec_from_file_location(
        "primal_dual_mappo_het_trans_distnet",
        BASE_CONFIG_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load config from {BASE_CONFIG_PATH}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.config)


BASE_CONFIG = load_base_config()


BASE_ENV_PARAMS = BASE_CONFIG["environment_options"]["environment_parameters"]
BASE_LINE_MVA_LIMIT = float(BASE_ENV_PARAMS.transmission_line_mva_limit)
BASE_TRANSMISSION_V_MIN = float(BASE_ENV_PARAMS.transmission_v_min)
BASE_TRANSMISSION_V_MAX = float(BASE_ENV_PARAMS.transmission_v_max)
BASE_TRANSMISSION_POWER_SCALE = BASE_CONFIG["environment_options"].get(
    "transmission_power_scale"
)
NETWORK_CONSTRAINT_NAMES = (
    "distribution_voltage",
    "transmission_voltage",
    "transmission_lineflow",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train TransDistNet with network constraints off/on and plot the comparison."
    )
    parser.add_argument("--seed", type=int, default=BASE_CONFIG["seed"])
    parser.add_argument(
        "--test-prop",
        type=float,
        default=BASE_CONFIG["test_fraction"],
        help="Fraction of CSV episodes held out for testing.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BASE_CONFIG["num_parallel_envs"],
        help="Number of parallel rollout episodes per primal update.",
    )
    parser.add_argument(
        "--num-dual-iterations",
        type=int,
        default=BASE_CONFIG["dual_updates"],
    )
    parser.add_argument(
        "--primal-steps-per-dual",
        type=int,
        default=BASE_CONFIG["policy_updates_per_dual_update"],
    )
    parser.add_argument("--ppo-epochs", type=int, default=BASE_CONFIG["ppo_epochs"])
    parser.add_argument("--print-every", type=int, default=BASE_CONFIG["print_every"])
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=BASE_CONFIG["learning_rate"],
    )
    parser.add_argument("--ent-coef", type=float, default=BASE_CONFIG["entropy_coefficient"])
    parser.add_argument("--line-mva-limit", type=float, default=BASE_LINE_MVA_LIMIT)
    parser.add_argument(
        "--transmission-v-min",
        type=float,
        default=BASE_TRANSMISSION_V_MIN,
        help="Lower PQ-bus transmission voltage limit used for the comparison.",
    )
    parser.add_argument(
        "--transmission-v-max",
        type=float,
        default=BASE_TRANSMISSION_V_MAX,
        help="Upper PQ-bus transmission voltage limit used for the comparison.",
    )
    parser.add_argument(
        "--transmission-power-scale",
        type=float,
        default=BASE_TRANSMISSION_POWER_SCALE,
        help="Explicit MW scale applied to feeder slack power before transmission PF.",
    )
    parser.add_argument("--rolling-window", type=int, default=16)
    parser.add_argument(
        "--out-prefix",
        default="trans_distnet_constraint_on_off_long",
        help="Output filename prefix under outputs/rl and outputs/rl/figures.",
    )
    return parser.parse_args()


def training_config_from_dict(raw_config: dict) -> TrainingConfig:
    config = TrainingConfig(hidden_dims=(16, 16), )
    field_names = {field.name for field in fields(TrainingConfig)}
    for key, value in raw_config.items():
        if key in field_names:
            setattr(config, key, value)
    return config


def make_config(args, dual_learning_rates: dict[str, float]) -> TrainingConfig:
    raw_config = deepcopy(BASE_CONFIG)
    environment_options = deepcopy(raw_config["environment_options"])
    environment_options["environment_parameters"] = environment_options["environment_parameters"].replace(
        transmission_v_min=args.transmission_v_min,
        transmission_v_max=args.transmission_v_max,
        transmission_line_mva_limit=args.line_mva_limit,
    )
    if args.transmission_power_scale is not None:
        environment_options["transmission_power_scale"] = args.transmission_power_scale
    raw_config.update(
        seed=args.seed,
        test_fraction=args.test_fraction,
        num_parallel_envs=args.batch_size,
        dual_updates=args.dual_updates,
        policy_updates_per_dual_update=args.policy_updates_per_dual_update,
        ppo_epochs=args.ppo_epochs,
        print_every=args.print_every,
        learning_rate=args.learning_rate,
        entropy_coefficient=args.entropy_coefficient,
        dual_learning_rates=dual_learning_rates,
        environment_options=environment_options,
    )
    return training_config_from_dict(raw_config)


def disable_network_dual_learning_rates(dual_learning_rates: dict[str, float]) -> dict[str, float]:
    updated = dict(dual_learning_rates)
    for name in NETWORK_CONSTRAINT_NAMES:
        updated[name] = 0.0
    return updated


def train_with_entry(
    config: TrainingConfig,
    provider: BaseEpisodeProvider,
) -> dict[str, np.ndarray]:
    """Run the algorithm boundary while keeping all update metrics on device."""
    provider.set_split("train")
    env = build_environment(config, data_split="train")
    learner = PRDL_MAPPO.build_learner(config, env)
    learner_state = learner.initialize(jax.random.PRNGKey(config.seed))
    episode_iterator = iter(provider)

    # Compile without advancing the scientific learner state.
    _, warmup_metrics = learner.update(
        learner_state,
        next(episode_iterator),
    )
    jax.block_until_ready(warmup_metrics)

    metric_rows = []
    for update_index in range(learner.total_updates):
        learner_state, metrics = learner.update(
            learner_state,
            next(episode_iterator),
        )
        metric_rows.append(metrics.metric_values)  # float32 (M,)
        if (
            update_index == 0
            or (update_index + 1) % learner.print_every == 0
            or update_index + 1 == learner.total_updates
        ):
            values = " | ".join(
                f"{name}={float(metrics.metric_values[index]):.4f}"
                for index, name in enumerate(learner.metric_names)
            )
            print(f"  step={update_index} | {values}")

    # float32 (U, M): one reduced row per completed learner update.
    metric_matrix = jnp.stack(metric_rows, axis=0)
    host_metrics = np.asarray(jax.device_get(metric_matrix), dtype=np.float32)
    return {
        name: host_metrics[:, metric_index]
        for metric_index, name in enumerate(learner.metric_names)
    }


def run_training(args) -> pd.DataFrame:
    runs = {
        "network_constraints_off": disable_network_dual_learning_rates(
            BASE_CONFIG["dual_learning_rates"]
        ),
        "network_constraints_on": dict(BASE_CONFIG["dual_learning_rates"]),
    }
    frames = []

    for run_name, dual_learning_rates in runs.items():
        print(f"\n=== {run_name} ===")
        config = make_config(args, dual_learning_rates)
        provider = GrainEpisodeProvider(
            agent_configs=config.agent_configs,
            profile_requirements=build_profile_requirements(
                config.agent_configs,
                DEVICE_SPECS,
            ),
            profile_assignments=config.profile_assignments,
            episode_length=config.episode_length,
            num_parallel_envs=config.num_parallel_envs,
            test_fraction=config.test_fraction,
            validation_fraction=config.validation_fraction,
            seed=config.seed,
            allowed_splits=("train", "validation"),
            data_storage=config.data_storage,
        )
        config.episode_provider = provider
        try:
            start = time.time()
            history = train_with_entry(config, provider)
            elapsed = time.time() - start
        finally:
            provider.close()

        df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in history.items()})
        df.insert(0, "step", np.arange(1, len(df) + 1))
        df.insert(0, "run", run_name)
        df["wall_time_s"] = elapsed
        frames.append(df)

        tail = df.tail(args.rolling_window)
        last = df.iloc[-1]
        print(
            f"FINAL {run_name}: "
            f"cost={last.cost:.4f}, "
            f"dist_vio={last.vio_distribution_voltage:.6f}, "
            f"dist_vio_last{args.rolling_window}={tail.vio_distribution_voltage.mean():.6f}, "
            f"trans_vio={last.vio_transmission_voltage:.6f}, "
            f"line_vio={last.vio_transmission_lineflow:.6f}, "
            f"line_vio_last{args.rolling_window}={tail.vio_transmission_lineflow.mean():.6f}"
        )

    return pd.concat(frames, ignore_index=True)


def add_plot_unit_columns(df: pd.DataFrame, args) -> pd.DataFrame:
    out = df.copy()
    # History stores episode-summed normalised violations. Voltage panels are
    # plotted in physical pu; non-voltage violation panels are plotted as %.
    dist_voltage_unit = (BASE_ENV_PARAMS.v_max - BASE_ENV_PARAMS.v_min) / 2.0
    trans_voltage_unit = (args.transmission_v_max - args.transmission_v_min) / 2.0
    out["vio_distribution_voltage_pu"] = (
        out["vio_distribution_voltage"] * dist_voltage_unit
    )
    out["vio_transmission_voltage_pu"] = (
        out["vio_transmission_voltage"] * trans_voltage_unit
    )
    out["vio_transmission_lineflow_pct"] = out["vio_transmission_lineflow"] * 100.0
    out["lam_distribution_voltage_per_pu"] = out["lam_distribution_voltage"] / 0.05
    out["lam_transmission_lineflow_per_pct"] = (
        out["lam_transmission_lineflow"] / 100.0
    )
    return out


def plot_history(df: pd.DataFrame, args, fig_path: Path):
    plot_df = add_plot_unit_columns(df, args)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    plots = [
        ("cost", "Episode Cost", "GBP / episode"),
        (
            "vio_distribution_voltage_pu",
            "Distribution Voltage Violation",
            "episode-average violation (pu)",
        ),
        (
            "vio_transmission_voltage_pu",
            "Transmission PQ Voltage Violation",
            "episode-average violation (pu)",
        ),
        (
            "vio_transmission_lineflow_pct",
            "Transmission Lineflow Violation",
            "episode-average violation (%)",
        ),
        (
            "lam_distribution_voltage_per_pu",
            "Lambda: Distribution Voltage",
            "dual multiplier per pu violation",
        ),
        (
            "lam_transmission_lineflow_per_pct",
            "Lambda: Transmission Lineflow",
            "dual multiplier per % violation",
        ),
    ]
    colors = {
        "network_constraints_off": "#4C78A8",
        "network_constraints_on": "#F58518",
    }

    for ax, (col, title, ylabel) in zip(axes.ravel(), plots):
        for run_name, group in plot_df.groupby("run", sort=False):
            color = colors.get(run_name)
            ax.scatter(group["step"], group[col], s=7, alpha=0.14, color=color)
            smooth = group[col].rolling(args.rolling_window, min_periods=1).mean()
            ax.plot(
                group["step"],
                smooth,
                label=f"{run_name} rolling-{args.rolling_window}",
                color=color,
                linewidth=2.5,
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    axes[0, 0].legend(loc="best")
    axes[-1, 0].set_xlabel("Primal update")
    axes[-1, 1].set_xlabel("Primal update")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path("outputs/rl")
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{args.out_prefix}_history.csv"
    fig_path = figure_dir / f"{args.out_prefix}_clean_pu_pct.png"

    history = run_training(args)
    history.to_csv(csv_path, index=False)
    plot_history(history, args, fig_path)

    print(f"CSV saved to {csv_path}")
    print(f"Figure saved to {fig_path}")


if __name__ == "__main__":
    main()
