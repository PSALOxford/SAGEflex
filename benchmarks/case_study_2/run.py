"""Run the paper's matched power-flow catalogue and implicit-gradient comparisons."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import pickle
import platform
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "distribution": (
        "bmatrixVal",
        "4Bus-DY-Bal",
        "4Bus-YY-Bal",
        "4Bus-YY-Bal-xfmr",
        "ieee13",
        "13BusOxEmf",
        "13BusXfmr",
        "ieee123",
        "eulv_reduced",
        "n5_1",
        "n5_2",
        "n4_3",
        "n2_5",
        "n5_7",
        "n3_5",
        "n5_6",
        "n4_1",
        "n10_1",
        "n4_2",
        "n4_6",
        "n10_3",
        "n4_5",
        "n10_5",
        "n10_2",
        "n5_4",
        "n10_6",
        "n5_8",
        "n1_3",
        "n1_2",
        "n10_4",
        "n3_4",
        "n3_6",
        "eulv",
        "n1_1",
        "n3_2",
        "n5_5",
        "n1_4",
        "n3_3",
        "n4_4",
        "n3_1",
        "n2_4",
        "n2_3",
        "n2_2",
        "n2_1",
        "n5_3",
        "ieee8500",
        "ieee8500_multi_10",
        "ieee8500_multi_100",
    ),
    "transmission": (
        "case4gs",
        "case5",
        "case6ww",
        "case9",
        "create_cigre_network_hv",
        "case14",
        "case24_ieee_rts",
        "GBreducednetwork",
        "case30",
        "case_ieee30",
        "case33bw",
        "case39",
        "case57",
        "case89pegase",
        "case118",
        "case145",
        "iceland",
        "case_illinois200",
        "case300",
        "case1354pegase",
        "GBnetwork",
        "case2848rte",
        "case2869pegase",
        "case3120sp",
        "case9241pegase",
        "ACTIVSg25k",
        "ACTIVSg70k",
    ),
}
BATCH_SIZES = (1, 100)
WORKERS = (1, 100)
SEED = 0
WARMUPS = 1
REPEATS = 5


def build_inputs(case, kind, output):
    import numpy as np
    from benchmarks.case_study_2.distribution_forward import distribution_case
    from benchmarks.case_study_2.transmission_forward import transmission_case

    settings = SimpleNamespace(
        case=case,
        solver="sparsax_klu",
        power_flow="implicit_zbus",
        batch_sizes=BATCH_SIZES,
        max_iterations=100,
        tolerance=1e-8,
        reference="prepared",
    )
    builder = distribution_case if kind == "distribution" else transmission_case
    network, _, _, multipliers, setup, contract = builder(
        settings, np.random.default_rng(SEED)
    )
    if kind == "distribution":
        normalization = max(
            np.abs(np.asarray(network.feeder.base_sw) / 1000).sum()
            + np.abs(np.asarray(network.feeder.base_sd) / 1000).sum(),
            1.0,
        )
    else:
        normalization = max(
            np.abs(np.asarray(network.fixed_p_load_pu)).sum() * network.base_mva * 1000,
            1.0,
        )
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "inputs.npz", multipliers=multipliers)
    with (output / "setup.pkl").open("wb") as stream:
        pickle.dump(setup, stream)
    settings = dict(
        case=case,
        kind=kind,
        seed=SEED,
        nodes=len(contract["voltage_rows"]),
        contract=contract,
        normalization=float(normalization),
        multipliers_sha256=hashlib.sha256(multipliers.tobytes()).hexdigest(),
    )
    # Distribution's node count includes unenergized conductors in the retained matrix.
    if kind == "distribution":
        settings["nodes"] = len(network.feeder.bus_voltage_base_V)
    (output / "case.json").write_text(json.dumps(settings, indent=2) + "\n")


def execute_job(job):
    from benchmarks.case_study_2.forward_catalogue import (
        measure_native,
        measure_external,
    )

    root = Path(job["root"])
    case, role = job["case"], job["role"]
    inputs = root / "inputs" / case
    settings = SimpleNamespace(
        batch_sizes=BATCH_SIZES, workers=WORKERS, warmups=WARMUPS, repeats=REPEATS
    )
    if role == "inputs":
        build_inputs(case, job["kind"], inputs)
    elif role == "external-forward":
        measure_external(inputs, root / role / case, settings)
    elif role == "external-gradient":
        from benchmarks.case_study_2.distribution_gradient_accuracy import (
            measure_external_gradients,
        )

        measure_external_gradients(case, root / "external" / case, inputs)
    elif role == "forward":
        measure_native(
            inputs, root / role / job["option"] / case, job["option"], settings
        )
    else:
        from benchmarks.case_study_2.distribution_gradient_time import measure_gradients

        measure_gradients(
            case,
            job["option"],
            BATCH_SIZES,
            root / "gradients" / job["option"] / case,
            REPEATS,
            inputs,
        )


def write_tables(forward, gradients, figures):
    """Use the same six tables for a fresh run and the paper records."""
    from benchmarks.case_study_2.large_networks import paper_statistics
    from benchmarks.case_study_2 import distribution_forward, transmission_forward
    from benchmarks.case_study_2 import (
        distribution_gradient_time,
        transmission_gradient_time,
    )
    from benchmarks.case_study_2 import (
        distribution_gradient_accuracy,
        transmission_gradient_accuracy,
    )
    distribution_forward.write_table(forward, figures)
    transmission_forward.write_table(forward, figures)
    distribution_gradient_time.write_table(gradients, figures)
    transmission_gradient_time.write_table(gradients, figures)
    distribution_gradient_accuracy.write_table(gradients, figures)
    transmission_gradient_accuracy.write_table(gradients, figures)
    (figures / "paper-summary.json").write_text(
        json.dumps(paper_statistics(forward, gradients), indent=2, allow_nan=False) + "\n"
    )


def render(output, cases, reference_catalogue=None, rechecks=()):
    from benchmarks.case_study_2.compare_pr import pooled_times
    from benchmarks.case_study_2.distribution_gradient_accuracy import collect_gradients
    from benchmarks.case_study_2.forward_catalogue import (
        collect_forward,
        plot_catalogue,
    )
    from benchmarks.case_study_2.large_networks import plot_large_networks

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    pooled = pooled_times(output, rechecks)
    forward = collect_forward(output, cases, reference_catalogue, pooled)
    plot_catalogue(forward, figures)
    plot_large_networks(forward, figures)
    gradients = collect_gradients(output, cases, pooled)
    write_tables(forward, gradients, figures)


def run_experiments(output, cases, stage, gpu, timeout, omit_cudss_joint=()):
    output.mkdir(parents=True, exist_ok=True)
    source_files = [
        *sorted((ROOT / "src/sageflex").rglob("*.py")),
        *sorted(Path(__file__).parent.glob("*.py")),
        ROOT / "benchmarks/paper_style.py",
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]
    hashes = {}
    for path in source_files:
        relative = path.relative_to(ROOT)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        saved = output / "source" / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, saved)
    specification = dict(
        cases=cases,
        batch_sizes=BATCH_SIZES,
        workers=WORKERS,
        seed=SEED,
        repeats=REPEATS,
        warmups=WARMUPS,
        alternating_gpu=dict(repeats=30, warmups=6, omit_cudss_joint=omit_cudss_joint),
        source_sha256=hashes,
        python=sys.version,
        platform=platform.platform(),
        cpu_model=subprocess.check_output(["lscpu"], text=True),
        gpu_inventory=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,driver_version,memory.total",
                "--format=csv",
            ],
            text=True,
        ),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        packages={
            name: metadata.version(name)
            for name in (
                "jax",
                "jaxlib",
                "numpy",
                "scipy",
                "pandapower",
                "OpenDSSDirect.py",
            )
        },
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    (output / f"protocol-{stage}.json").write_text(json.dumps(specification, indent=2) + "\n")
    campaigns = {
        "cpu": (("forward", ("cpu_direct", "native_direct_cpu")),
                ("gradients", ("native_cpu", "klu_cpu"))),
        "auxiliary": (("forward", ("native_gpu",)),),
        "inputs": (("inputs", (None,)),),
        "external-forward": (("external-forward", (None,)),),
        "external-gradient": (("external-gradient", (None,)),),
    }
    stages = ("inputs", "external-forward", "external-gradient", "cpu", "auxiliary") if stage == "all" else (stage,)
    for case in cases:
        kind = next(kind for kind, names in CASES.items() if case in names)
        for role, options in (entry for name in stages for entry in campaigns[name]):
            for option in options:
                name = f"{case}-{role}" + (f"-{option}" if option else "")
                job = dict(
                    root=str(output), case=case, kind=kind, role=role, option=option
                )
                path = output / "jobs" / f"{name}.json"
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(job, indent=2) + "\n")
                if role == "forward":
                    report_path = output / role / option / case / "report.json"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    report_path.write_text(json.dumps(dict(case=case, option=option, rows=[], status="running")) + "\n")
                environment = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    JAX_PLATFORMS=(
                        "cuda" if option and option.endswith("gpu") else "cpu"
                    ),
                    XLA_PYTHON_CLIENT_PREALLOCATE="false",
                    JAX_ENABLE_X64="1",
                    JAX_ENABLE_COMPILATION_CACHE="false",
                    MPLCONFIGDIR="/tmp/sageflex-benchmark-matplotlib",
                )
                for variable in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                ):
                    if role in ("gradients", "forward") and not option.endswith("gpu"):
                        environment.pop(variable, None)
                    else:
                        environment[variable] = "1"
                command = [
                    sys.executable,
                    "-m",
                    "benchmarks.case_study_2.run",
                    "--job",
                    str(path),
                ]
                print(name, flush=True)
                with path.with_suffix(".log").open("w") as log:
                    job_process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        code = job_process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        # Stop the persistent reference workers with their timed-out job.
                        os.killpg(job_process.pid, signal.SIGKILL)
                        job_process.wait()
                        code = "time_budget"
                path.with_suffix(".status.json").write_text(
                    json.dumps(dict(returncode=code)) + "\n"
                )
                if code != 0:
                    # A solver failure is a measured catalogue outcome, not a successful timing.
                    if role == "forward":
                        # A later batch can fail after an earlier one has finished.
                        report = json.loads(report_path.read_text())
                        report["status"] = str(code)
                        report_path.write_text(json.dumps(report, indent=2) + "\n")
                    elif role == "gradients":
                        target = output / role / option / case
                        target.mkdir(parents=True, exist_ok=True)
                        for width in BATCH_SIZES:
                            report = target / f"b{width}.json"
                            record = (
                                json.loads(report.read_text())
                                if report.exists()
                                else {}
                            )
                            if record.get("phase") != "complete":
                                record.update(
                                    phase="failed",
                                    error=str(code),
                                    failed_stage=record.get("phase", "execution"),
                                )
                                report.write_text(json.dumps(record, indent=2) + "\n")
                    else:
                        raise RuntimeError(
                            f'{name} failed; inspect {path.with_suffix(".log")}'
                        )
    if stage == "all":
        from benchmarks.case_study_2.interleaved import run_gpu

        run_gpu(output, cases, gpu, BATCH_SIZES, omit_cudss_joint)
        render(output, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[case for cases in CASES.values() for case in cases],
    )
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "inputs",
            "gpu",
            "cpu",
            "external-forward",
            "auxiliary",
            "external-gradient",
            "plot",
        ),
        default="all",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--reference-catalogue", type=Path, help="Reuse published external worker times in --stage plot.")
    parser.add_argument("--inputs", type=Path, help="Prepared inputs for --stage gpu.")
    parser.add_argument("--rechecks", nargs="+", type=Path, default=(),
                        help="Include every timed GPU call from these repeat runs in the medians.")
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCH_SIZES, default=BATCH_SIZES)
    parser.add_argument("--omit-cudss-joint", nargs="+", default=(), metavar="NETWORK:B",
                        help="Omit cuDSS value and gradient calls that exceed GPU memory.")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    if args.job:
        execute_job(json.loads(args.job.read_text()))
    elif args.stage == "gpu":
        from benchmarks.case_study_2.interleaved import run_gpu

        run_gpu(args.output, args.cases, args.gpu, args.batches, args.omit_cudss_joint, args.inputs)
    elif args.stage == "plot":
        render(args.output.resolve(), args.cases, args.reference_catalogue, args.rechecks)
    else:
        run_experiments(
            args.output.resolve(), args.cases, args.stage, args.gpu, args.timeout, args.omit_cudss_joint
        )
