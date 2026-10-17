"""Train or replay one gallery policy. Run from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
from PIL import Image

matplotlib.use("Agg")

from sageflex import load_config, train, evaluate
from sageflex.evaluation.runs import animate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="Train a Python experiment config first.")
    source.add_argument("--run", type=Path, help="Replay an existing compatible run.")
    parser.add_argument("--output", type=Path, required=True, help="GIF destination.")
    args = parser.parse_args()
    if args.config:
        config = load_config(args.config)
        training_run = train(config, config_path=args.config)
        if training_run.interrupted:
            raise SystemExit("Training was interrupted. Resume the run before exporting the gallery.")
        run = Path(training_run.run_directory)
    else:
        run = args.run
    print(f"Gallery run: {run}", flush=True)
    evaluate(run, evaluation_seeds=(1001,), max_episodes=3)
    animate_run(run, save_path=args.output, evaluation_seed=1001,
                episode_index=0, frame_stride=2, fps=8, show_device_history=True)
    with Image.open(args.output) as image:
        image.seek(image.n_frames - 1)
        image.convert("RGB").save(args.output.with_suffix(".png"))
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    training = [record for record in records if record["kind"] == "train"]
    # Store the unrounded evidence alongside the image. Three test days are a
    # preview, not a benchmark or an estimate over the complete test season.
    metadata = {
        "run": run.name,
        "episode_index": 0,
        "evaluation_seed": 1001,
        "deterministic": True,
        "display_frame_stride": 2,
        "show_device_history": True,
        "gif_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "selection": json.loads((run / "selection.json").read_text()),
        "evaluation": json.loads((run / "evaluation.json").read_text()),
        "runtime": json.loads((run / "metadata.json").read_text()),
        "dataset": json.loads((run / "dataset.json").read_text()),
        "training_windows": [
            {"step": record["step"], "metrics": record["metrics"]}
            for record in (training[0], training[-1])
        ],
        "validation_history": [
            {"step": record["step"], "metrics": record["metrics"]}
            for record in records if record["kind"] == "evaluation" and record["split"] == "validation"
        ],
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
