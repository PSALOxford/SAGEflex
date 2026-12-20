"""Run the three matched environments defined in conf/figure4.py."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from conf.figure4 import experiment, prepare


def main():
    from scripts.learning import (
        train_experiments,
        plot_learning,
    )
    from scripts.dispatch import (
        evaluate,
        export_measurements,
        plot_dispatch,
        screen,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--environments", nargs="+", choices=("hems", "distribution", "coupled"), default=("hems", "distribution", "coupled"))
    parser.add_argument("--hems-records", type=Path)
    parser.add_argument("--coupled-records", type=Path)
    parser.add_argument(
        "--stage", choices=("all", "screen", "train", "evaluate", "plot"), default="all"
    )
    args = parser.parse_args()
    if args.output is not None:
        args.output = (ROOT / args.output).resolve()
    if args.prepare_data:
        prepare(ROOT / "data/coupling_illustration")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "screen"):
        for environment in ("distribution", "coupled"):
            if environment not in args.environments:
                continue
            config_path = args.output / f"{environment}_screen.py"
            config_path.write_text(
                "from conf.figure4 import experiment\n"
                f"config = experiment({environment!r})\n"
            )
            screen(config_path, args.output / "screen" / environment)
    if args.stage in ("all", "train"):
        train_experiments(args.output, args.environments)
    if args.stage in ("all", "evaluate"):
        for environment in args.environments:
            for mode in ("limited", "ignored"):
                run = Path(
                    json.loads((args.output / f"{environment}_{mode}.json").read_text())[
                        "run_directory"
                    ]
                )
                evaluate(run, run / "traces")
    if args.stage in ("all", "evaluate", "plot"):
        figures = args.output / "figures"
        figures.mkdir(exist_ok=True)
        if args.stage != "plot":
            export_measurements(args.output, figures, args.hems_records, args.coupled_records)
        plot_learning(figures)
        plot_dispatch(figures)


if __name__ == "__main__":
    main()
