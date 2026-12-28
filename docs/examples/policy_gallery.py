"""Train or replay one gallery policy from the repository root."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
from PIL import Image

matplotlib.use("Agg")

import sageflex
from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.evaluation.rollouts import iter_policy_rollouts
from sageflex.evaluation.runs import load_selected_policy, open_evaluation_runtime
from sageflex.viz_tools import animate_rollout

# Only the illustrative rollout uses these settings. Retain the training
# configuration when checking the run and selecting a validation checkpoint.
SCENARIOS = {
    "hems": {},
    "ieee13": {
        "capacity_scale": 1.4,
        "feeder_base_load_scale": 0.2,
        "line_amp_limit": 200.0,
    },
    "ieee123": {
        "capacity_scale": 7.4,
        "feeder_base_load_scale": 0.27,
        "line_amp_limit": 360.0,
    },
    "transdistnet": {
        "capacity_scale": 32.0,
        "feeder_base_load_scale": 0.27,
        "line_amp_limit": 200.0,
        "power_scale": 27.0,
    },
}
EPISODE = 5
SEED = 1001


def replay_config(config):
    options = dict(config.environment_options)
    case = "transdistnet" if "distribution_feeders" in options else config.network_name
    settings = SCENARIOS[case].copy()
    if case == "transdistnet":
        scale = settings.pop("power_scale")
        options["distribution_feeders"] = tuple(
            replace(network, power_scale=scale)
            for network in options["distribution_feeders"]
        )
    if settings:
        options["environment_parameters"] = options["environment_parameters"].replace(
            **settings
        )
    return case, replace(config, environment_options=options)


def export(run, destination):
    """Render one illustrative test episode and retain validation evidence."""
    bundle = RunBundle.open(run)
    dataset = json.loads((run / "dataset.json").read_text())["dataset"]
    splits = dataset["split_episode_ids"]
    with open_evaluation_runtime(bundle, data_path="gallery/test") as trained:
        statistics = trained.episode_provider.get_normalization_stats("train")
        test_path = trained.episode_provider.dataset_root
        test_digest = trained.episode_provider.dataset_identity.content_sha256
        splits.update(trained.episode_provider.dataset_splits)
        policy, _, digest = load_selected_policy(bundle, trained)
        case, config = replay_config(trained.config)

    with sageflex.build_experiment(
        config,
        purpose="evaluation",
        data_path=test_path,
        normalization_stats=statistics,
    ) as runtime:
        env = runtime.environment
        rollout = next(
            iter_policy_rollouts(
                env,
                policy,
                evaluation_seed=SEED,
                episode_indices=(EPISODE,),
                deterministic=True,
                include_grid_telemetry=case != "hems",
            )
        )
        animate_rollout(
            env,
            rollout,
            title="GradMAP",
            save_path=destination,
            fps=8,
            dpi=100,
            show=False,
            peak_hours=(16, 19),
        )
        # Select the last interval before the evening tariff window on heat plots.
        poster = 63 if "heat_pump" in env.device_types_list else 48
    with Image.open(destination) as image:
        image.seek(poster)
        image.convert("RGB").save(destination.with_suffix(".png"))
    payload = {
        "gif_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "display_frame_stride": 1,
    }
    records = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    training = [r for r in records if r["kind"] == "train"]
    validation = [
        r for r in records if r["kind"] == "evaluation" and r["split"] == "validation"
    ]
    payload.update(
        case=case,
        run=run.name,
        episode_index=EPISODE,
        evaluation_seed=SEED,
        day=len(splits["train"]) + len(splits["validation"]) + EPISODE,
        deterministic=True,
        peakHours=[16, 19],
        scenario=SCENARIOS[case],
        policy_sha256=digest,
        selection=json.loads((run / "selection.json").read_text()),
        dataset={
            "content_digest": dataset["content_digest"],
            "test_digest": test_digest,
            "split_sizes": {k: len(v) for k, v in splits.items()},
        },
        training_windows=[
            {"step": r["step"], "metrics": r["metrics"]}
            for r in (training[0], training[-1])
        ],
        validation_history=[
            {"step": r["step"], "metrics": r["metrics"]} for r in validation
        ],
    )
    destination.with_suffix(".json").write_text(
        json.dumps(payload, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="Train a gallery config first.")
    source.add_argument(
        "--run", type=Path, help="Replay an existing compatible gallery run."
    )
    parser.add_argument("--output", type=Path, required=True, help="GIF destination.")
    args = parser.parse_args()
    if args.output.suffix != ".gif":
        parser.error("Use a .gif destination")
    if args.config:
        training = sageflex.train(
            sageflex.load_config(args.config), config_path=args.config
        )
        if training.interrupted:
            raise SystemExit(
                "Training was interrupted. Resume the run before exporting the gallery."
            )
        args.run = Path(training.run_directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.run, args.output)


if __name__ == "__main__":
    main()
