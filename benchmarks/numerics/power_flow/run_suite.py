"""Run each network in a fresh process and retain failed numerical outcomes."""

import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("distribution", "transmission"))
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--solver", default="spineax_cudss")
    parser.add_argument("--power-flow", default="implicit_zbus")
    parser.add_argument("--derivative", default="implicit")
    parser.add_argument("--timeout", type=float, help="Maximum wall seconds per case, including setup and compilation.")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = args.cases
    not_assessed = {}
    if cases is None and args.kind == "distribution":
        from sageflex.networks import DistributionNetwork
        # This driver builds an ABC-slot admittance-equivalent OpenDSS circuit.
        # The compact original-conductor model has a separate reference check.
        not_assessed = {"ieee8500": "Compact conductor model; use tests/unit/numerics/test_ieee8500.py for frozen-OpenDSS validation. No live OpenDSS timing in this driver."}
        cases = tuple(name for name in DistributionNetwork.available_networks() if name not in not_assessed)
        for name, reason in not_assessed.items():
            print(f"Not assessed: {name}: {reason}", flush=True)
    elif cases is None:
        from pandapower.networks import power_system_test_cases
        cases = [
            name for name, factory in vars(power_system_test_cases).items()
            if inspect.isfunction(factory)
            and factory.__module__ == power_system_test_cases.__name__
            and name != "sorted_from_json" and not name.startswith("_")
        ]
        cases.append("create_cigre_network_hv")

    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    runtime = None
    for name in cases:
        report_path = args.output / f"{name}.json"
        log_path = args.output / f"{name}.log"
        command = [
            sys.executable, "-m", f"benchmarks.numerics.power_flow.{args.kind}",
            "--case", name, "--batch-size", str(args.batch_size),
            "--solver", args.solver, "--warmups", str(args.warmups),
            "--repeats", str(args.repeats), "--output", str(report_path),
        ]
        if args.kind == "distribution":
            command.extend(("--power-flow", args.power_flow, "--derivative", args.derivative))
        print(f"Running {name} ({args.kind}, {args.solver}, batch={args.batch_size})", flush=True)
        start = time.perf_counter()
        with log_path.open("w") as log:
            try:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                exit_code = completed.returncode
                termination = "completed"
            except subprocess.TimeoutExpired:
                exit_code = None
                termination = "time_budget"
        entry = {
            "network": name, "command": command, "exit_code": exit_code,
            "termination": termination,
            "wall_seconds": time.perf_counter() - start, "log": log_path.name,
        }
        if exit_code == 0:
            report = json.loads(report_path.read_text())
            if runtime is None:
                runtime = report["runtime"]
            assert runtime == report["runtime"], "Freeze code and dependencies before a benchmark campaign."
            entry.update({
                "report": report_path.name,
                "matched": report["agreement"]["matched"],
                "gradient_valid": report["sageflex"]["gradient_valid"],
                "independent_gradient_valid": report["independent_gradient"]["valid"],
                "measurements": {key: field for key, field in report.items() if key != "runtime"},
            })
        entry["passed"] = bool(
            exit_code == 0 and entry["matched"]
            and entry["gradient_valid"] and entry["independent_gradient_valid"]
        )
        reports.append(entry)
        (args.output / "index.json").write_text(json.dumps({
            "kind": args.kind, "solver": args.solver,
            "power_flow": args.power_flow if args.kind == "distribution" else "newton_raphson",
            "derivative": args.derivative if args.kind == "distribution" else "implicit",
            "case_wall_budget_seconds": args.timeout,
            "batch_size": args.batch_size, "requested_cases": list(cases),
            "not_assessed": not_assessed,
            "runtime": runtime,
            "reports": reports,
        }, indent=2) + "\n")
        print(f"  {'passed' if entry['passed'] else 'FAILED'} ({entry['wall_seconds']:.1f}s)", flush=True)
    raise SystemExit(0 if all(entry["passed"] for entry in reports) else 1)


if __name__ == "__main__":
    main()
