"""Replay recorded CS4 batches on four GPUs, one process per GPU."""

import argparse
import json
import os
from pathlib import Path
import sys


def replay(output, run, test_data_path):
    from scripts.learning_curves import measure_paired_training

    rank = int(os.environ["SLURM_PROCID"])
    workers = int(os.environ["SLURM_NTASKS"])
    measure_paired_training(
        run, output / f"baseline-{rank}", parallel_envs=4,
        update_indices=range(rank + 1, 401, workers),
    )
    if rank == 0:
        # Release the training arrays and factors before the held-out replay.
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.replay",
                str(output),
                "evaluate",
                "--test-data-path", test_data_path,
            ],
        )


def merge(output, run):
    import numpy as np
    from scripts.learning_curves import learning_arrays, plot_learning

    rows = [
        json.loads(line)
        for rank in range(int(os.environ["SLURM_NTASKS"]))
        for line in (output / f"baseline-{rank}/updates.jsonl").read_text().splitlines()
    ]
    rows.sort(key=lambda row: row["update"])
    assert [row["update"] for row in rows] == list(range(1, 401))
    paired = output / "baseline"
    paired.mkdir(exist_ok=True)
    (paired / "updates.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    arrays = learning_arrays(run, paired)
    np.savez_compressed(output / "training.npz", **arrays)
    plot_learning(arrays, output / "figures")


if __name__ == "__main__":
    from conf.config import PAPER_PROFILES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("shard", "evaluate", "merge"))
    parser.add_argument("--test-data-path", default=f"{PAPER_PROFILES}/test")
    args = parser.parse_args()
    run = Path(json.loads((args.output / "run.json").read_text())["run_directory"])
    if args.stage == "shard":
        replay(args.output, run, args.test_data_path)
    elif args.stage == "evaluate":
        from scripts.held_out_metrics import evaluate_run

        evaluate_run(run, args.output / "evaluation", data_path=args.test_data_path,
                     days=tuple(range(31)))
    else:
        merge(args.output, run)
