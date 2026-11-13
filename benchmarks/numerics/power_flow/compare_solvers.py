"""Exercise every public solver configuration on the same selected cases."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("distribution", "transmission"))
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(1, 300))
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.kind == "distribution":
        cases = args.cases or ("ieee13", "ieee123", "eulv_reduced")
        configurations = (
            ("explicit_zbus", "implicit", "native_gmres"),
            ("explicit_zbus", "implicit", "native_bicgstab"),
            ("explicit_zbus", "unrolled", "native_gmres"),
            ("explicit_zbus", "unrolled", "native_bicgstab"),
            ("implicit_zbus", "implicit", "native_gmres"),
            ("implicit_zbus", "implicit", "native_bicgstab"),
            ("implicit_zbus", "implicit", "spineax_cudss"),
        )
    else:
        cases = args.cases or ("case14", "case30", "case118", "case300")
        configurations = tuple(
            ("newton_raphson", "implicit", solver)
            for solver in ("native_gmres", "native_bicgstab", "spineax_cudss")
        )

    args.output.mkdir(parents=True, exist_ok=True)
    runs = []
    runtime = None
    for batch_size in args.batch_sizes:
        for power_flow, derivative, solver in configurations:
            if args.native_only and solver == "spineax_cudss":
                continue
            name = f"{power_flow}_{derivative}_{solver}_b{batch_size}"
            output = args.output / name
            command = [
                sys.executable, "-m", "benchmarks.numerics.power_flow.run_suite",
                args.kind, "--cases", *cases, "--batch-size", str(batch_size),
                "--solver", solver, "--power-flow", power_flow,
                "--derivative", derivative, "--timeout", str(args.timeout),
                "--warmups", str(args.warmups), "--repeats", str(args.repeats),
                "--output", str(output),
            ]
            print(f"\n{name}", flush=True)
            completed = subprocess.run(command)
            suite = json.loads((output / "index.json").read_text())
            if suite["runtime"] is not None:
                if runtime is None:
                    runtime = suite["runtime"]
                assert runtime == suite["runtime"], "Freeze source and dependencies throughout the matrix."
            runs.append({
                "configuration": name, "command": command,
                "exit_code": completed.returncode,
                "suite": {key: field for key, field in suite.items() if key != "runtime"},
            })
            (args.output / "matrix.json").write_text(json.dumps({
                "kind": args.kind, "cases": list(cases),
                "native_only": args.native_only, "runtime": runtime, "runs": runs,
            }, indent=2) + "\n")
    raise SystemExit(0 if all(run["exit_code"] == 0 for run in runs) else 1)


if __name__ == "__main__":
    main()
