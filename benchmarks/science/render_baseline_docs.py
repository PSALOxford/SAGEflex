#!/usr/bin/env python3
"""Render the canonical science-baseline page from validated JSON evidence."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
from statistics import mean, pstdev
from typing import Any

import jsonschema


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = Path(__file__).with_name("science_baseline.schema.json")
RESULTS_DIRECTORY = Path(__file__).with_name("results")
DOCUMENTATION_OUTPUT = REPOSITORY_ROOT / "docs" / "science-baselines.md"
BASELINES = (
    (
        "hems-ippo-pilot-v1",
        "HEMS",
        "hems",
        "ippo",
        "certified_fixture_only",
        "hems-copper-plate/action-v2",
    ),
    (
        "distnet-primal-dual-pilot-v1",
        "Distribution (IEEE13)",
        "distnet",
        "primal_dual_marl",
        "pending",
        "DistNet-v0/pending",
    ),
    (
        "trans-distnet-primal-dual-pilot-v1",
        "Transmission-distribution (case14 + IEEE13)",
        "trans_distnet",
        "primal_dual_marl",
        "pending",
        "TransDistNet-v0/pending",
    ),
)


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"Science evidence contains non-finite JSON number: {value}")


def _read_json(path: Path) -> dict[str, Any]:
    document = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )
    if not isinstance(document, dict):
        raise ValueError(f"Science evidence must be a JSON object: {path}")
    return document


def _validate_record(
    path: Path,
    record: dict[str, Any],
    expected_id: str,
    expected_environment: str,
    expected_algorithm: str,
    expected_differentiability: str,
    expected_certificate: str,
    validator: jsonschema.protocols.Validator,
) -> None:
    validator.validate(record)
    baseline_id = record["baseline"]["id"]
    if baseline_id != expected_id:
        raise ValueError(
            f"Expected baseline {expected_id!r}, found {baseline_id!r} in {path}."
        )
    baseline = record["baseline"]
    if (
        baseline["environment"] != expected_environment
        or baseline["algorithm"] != expected_algorithm
    ):
        raise ValueError(f"Science baseline intent disagrees with its ID: {path}")
    differentiability = baseline["differentiability"]
    if (
        differentiability["status"] != expected_differentiability
        or differentiability["certificate_id"] != expected_certificate
    ):
        raise ValueError(
            f"Science differentiability claim disagrees with its ID: {path}"
        )
    if record["source"]["dirty"]:
        raise ValueError(f"Science docs reject dirty source evidence: {path}")
    if record["runtime"]["lockfile"]["installed_deviations"]:
        raise ValueError(f"Science docs reject lockfile deviations: {path}")

    rows = record["rows"]
    if [row["training_seed"] for row in rows] != [3, 7, 11]:
        raise ValueError(f"Science rows must be ordered by seed 3, 7, 11: {path}")
    for row in rows:
        _validate_seed_row(row, path)
    costs = [float(row["economic_cost_mean"]) for row in rows]
    aggregate = record["aggregate"]["economic_cost_mean"]
    if not math.isclose(
        float(aggregate["mean"]), mean(costs), rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(f"Science cost mean disagrees with seed rows: {path}")
    if not math.isclose(
        float(aggregate["population_std"]),
        pstdev(costs),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(f"Science cost standard deviation disagrees with rows: {path}")


def _require_frequency(
    numerator: int,
    denominator: int,
    frequency: float,
    label: str,
) -> None:
    if numerator > denominator:
        raise ValueError(f"{label} count exceeds its denominator.")
    expected = numerator / denominator if denominator else 0.0
    if not math.isclose(float(frequency), expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label} frequency disagrees with its counts.")


def _validate_seed_row(row: dict[str, Any], path: Path) -> None:
    seed = row["training_seed"]
    if row["terminated_count"] + row["truncated_count"] != row["episode_count"]:
        raise ValueError(f"Seed {seed} episode endings disagree in {path}.")

    for scope in ("agent_constraints", "global_constraints"):
        for name, values in row[scope].items():
            _require_frequency(
                values["violation_events"],
                values["applicable_events"],
                values["frequency"],
                f"Seed {seed} {scope}.{name}",
            )

    for name, solver in row["solvers"].items():
        observations = solver["observation_count"]
        _require_frequency(
            solver["failure_count"],
            observations,
            solver["failure_frequency"],
            f"Seed {seed} solver {name}",
        )
        residual_count = (
            solver["finite_residual_count"] + solver["nonfinite_residual_count"]
        )
        if residual_count != observations:
            raise ValueError(f"Seed {seed} solver {name} residual counts disagree.")
        if observations != row["step_count"]:
            raise ValueError(f"Seed {seed} solver {name} step count disagrees.")


def load_records(results_directory: Path) -> list[tuple[Path, str, dict[str, Any]]]:
    """Load the three fixed practical-pilot records in presentation order."""
    schema = _read_json(SCHEMA_PATH)
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator = validator_class(schema)

    records: list[tuple[Path, str, dict[str, Any]]] = []
    for (
        baseline_id,
        label,
        environment,
        algorithm,
        differentiability,
        certificate,
    ) in BASELINES:
        path = results_directory / f"{baseline_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing canonical science evidence: {path}")
        record = _read_json(path)
        _validate_record(
            path,
            record,
            baseline_id,
            environment,
            algorithm,
            differentiability,
            certificate,
            validator,
        )
        records.append((path, label, record))

    commits = {record["source"]["commit"] for _, _, record in records}
    if len(commits) != 1:
        raise ValueError("One science-baseline page cannot mix source commits.")
    lock_hashes = {
        record["runtime"]["lockfile"]["sha256"] for _, _, record in records
    }
    if len(lock_hashes) != 1:
        raise ValueError("One science-baseline page cannot mix lockfile identities.")
    dataset_fingerprints = {
        record["dataset"]["fingerprint"] for _, _, record in records
    }
    if len(dataset_fingerprints) != 1:
        raise ValueError("One science-baseline page cannot mix dataset identities.")
    return records


def _markdown(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _constraint_peak(constraints: dict[str, dict[str, Any]]) -> str:
    name, values = max(
        constraints.items(),
        key=lambda item: (float(item[1]["frequency"]), item[0]),
    )
    return f"{name} {float(values['frequency']):.4f}"


def _reliability(rows: list[dict[str, Any]]) -> str:
    network_failures = sum(
        row["global_constraints"].get(
            "network_failure",
            {"violation_events": row["solvers"]["network"]["failure_count"]},
        )["violation_events"]
        for row in rows
    )
    # `network` is the authoritative aggregate; component entries are details.
    solvers = [row["solvers"]["network"] for row in rows]
    solver_failures = sum(solver["failure_count"] for solver in solvers)
    nonfinite_residuals = sum(
        solver["nonfinite_residual_count"] for solver in solvers
    )
    residual_max = max(
        (float(solver["residual_max"] or 0.0) for solver in solvers),
        default=0.0,
    )
    return (
        f"network failures {network_failures}; solver failures {solver_failures}; "
        f"non-finite residuals {nonfinite_residuals}; max residual {residual_max:.3e}"
    )


def _differentiability(record: dict[str, Any]) -> str:
    evidence = record["baseline"]["differentiability"]
    if evidence["status"] == "certified_fixture_only":
        return f"fixture only ({evidence['certificate_id']})"
    return f"pending ({evidence['certificate_id']})"


def _runtime(record: dict[str, Any]) -> str:
    runtime = record["runtime"]
    jax = runtime["jax"]
    device = jax["devices"][0]
    return (
        f"{device['kind']}; driver {runtime['accelerator_driver']['version']}; "
        f"Python {runtime['python']}; JAX {runtime['packages']['jax']}"
    )


def render(records: list[tuple[Path, str, dict[str, Any]]]) -> str:
    """Return the complete generated MyST Markdown page."""
    lines = [
        "# Reproducible science baselines",
        "",
        "<!-- Generated by benchmarks/science/render_baseline_docs.py. -->",
        "",
        (
            "These are three-seed **practical protocol calibrations**, not "
            "convergence claims. Each sweep locks its single candidate from "
            "validation cost, creates three fresh train-only final fits, and only "
            "then evaluates their selected policies on the held-out test episodes. "
            "Cost and constraint outcomes below are test results; the untouched "
            "JSON retains every seed, constraint, solver, policy hash, report hash, "
            "source, dataset, lockfile, and runtime identity."
        ),
        "",
        (
            "**Historical protocol notice:** these immutable v0.1 records were "
            "generated before proportional time-series splits became strictly "
            "chronological. Their recorded train/validation/test IDs were shuffled "
            "by the old split protocol, so the numbers remain reproducible only at "
            "the pinned source commit and must not be treated as current reference "
            "results. New baselines require regeneration with chronological splits."
        ),
        "",
        "| Task | Algorithm | Test economic cost (GBP, mean ± population std) | Test coverage | Reliability | Differentiability | Runtime | Commit | Evidence |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for path, label, record in records:
        aggregate = record["aggregate"]["economic_cost_mean"]
        rows = record["rows"]
        episode_counts = {row["episode_count"] for row in rows}
        if len(episode_counts) != 1:
            raise ValueError(f"Seed rows have mixed episode counts: {path}")
        coverage = f"3 seeds × {episode_counts.pop()} episodes"
        evidence_path = path.relative_to(REPOSITORY_ROOT).as_posix()
        lines.append(
            "| "
            + " | ".join(
                _markdown(value)
                for value in (
                    label,
                    record["baseline"]["algorithm"],
                    f"{aggregate['mean']:.6f} ± {aggregate['population_std']:.6f}",
                    coverage,
                    _reliability(rows),
                    _differentiability(record),
                    _runtime(record),
                    record["source"]["commit"],
                    f"[JSON](../{evidence_path})",
                )
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-seed held-out results",
            "",
            (
                "A normal horizon ending is reported as `truncated`; `terminated` "
                "records an early task or solver failure. Constraint entries show "
                "the largest event-frequency field in each scope, not a weighted "
                "score."
            ),
            "",
            "| Task | Training seed | Cost mean (GBP) | Episodes / steps | Terminated / truncated | Highest agent violation | Highest global violation | Solver max residual |",
            "| --- | ---: | ---: | --- | --- | --- | --- | ---: |",
        ]
    )
    for _, label, record in records:
        for row in record["rows"]:
            solver_residual = float(
                row["solvers"]["network"]["residual_max"] or 0.0
            )
            lines.append(
                "| "
                + " | ".join(
                    _markdown(value)
                    for value in (
                        label,
                        row["training_seed"],
                        f"{row['economic_cost_mean']:.6f}",
                        f"{row['episode_count']} / {row['step_count']}",
                        f"{row['terminated_count']} / {row['truncated_count']}",
                        _constraint_peak(row["agent_constraints"]),
                        _constraint_peak(row["global_constraints"]),
                        f"{solver_residual:.3e}",
                    )
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Protocol and certification boundary",
            "",
            (
                "All records use deterministic independent evaluation with seed "
                "`314159`, the current-observation information set, legacy shuffled "
                "split seed `20260801`, training seeds `3`, `7`, and `11`, and "
                "`train_only` final fits. These historical split semantics are not "
                "the current chronological protocol. HEMS gradients are certified "
                "only for the dedicated fixture named by its evidence; the HEMS RL "
                "fleet does not inherit that certificate. The distribution record "
                "remains pending at its pinned source commit; the later "
                "`distnet-implicit/action-v1` certificate does not apply "
                "retroactively. The coupled record likewise remains pending at "
                "its pinned source commit; the later "
                "`trans-distnet-implicit/action-v1` certificate does not apply "
                "retroactively."
            ),
            "",
            "## Exact replay commands",
            "",
            (
                "Run each command from the recorded source commit. The commands "
                "clear numerically relevant ambient variables and expose exactly "
                "one GPU."
            ),
        ]
    )
    for index, (path, label, record) in enumerate(records, start=1):
        evidence_path = path.relative_to(REPOSITORY_ROOT).as_posix()
        sweep_command = record["command"]
        try:
            uv_index = sweep_command.index("uv")
            output_index = sweep_command.index("--output") + 1
            sweep_output = sweep_command[output_index]
        except (ValueError, IndexError) as error:
            raise ValueError(f"Science replay command is incomplete: {path}") from error
        export_command = [
            *sweep_command[:uv_index],
            "uv",
            "run",
            "--isolated",
            "--locked",
            "--extra",
            "cuda12",
            "python",
            "benchmarks/science/export_baseline.py",
            "--baseline",
            record["baseline"]["id"],
            "--sweep-bundle",
            sweep_output,
            "--uv-extra",
            "cuda12",
            "--output",
            f"{sweep_output}/science-baseline.json",
        ]
        lines.extend(
            [
                "",
                f"### {index}. {label}",
                "",
                f"Evidence: [`{evidence_path}`](../{evidence_path})",
                "",
                "```bash",
                "# Generate the sweep and held-out final evaluations.",
                shlex.join(sweep_command),
                "",
                "# Validate and export the canonical JSON evidence.",
                shlex.join(export_command),
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render documentation from the three science baselines."
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument("--output", type=Path, default=DOCUMENTATION_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail when the committed documentation differs from generated output.",
    )
    args = parser.parse_args()

    records = load_records(args.results_dir.resolve())
    output = args.output.resolve()
    rendered_document = render(records)
    if args.check:
        if (
            not output.is_file()
            or output.read_text(encoding="utf-8") != rendered_document
        ):
            raise SystemExit(
                "Science baseline documentation is out of date; run "
                "`uv run python benchmarks/science/render_baseline_docs.py`."
            )
        print(f"Science baseline documentation is current: {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered_document, encoding="utf-8")
    print(f"Science baseline documentation: {output}")


if __name__ == "__main__":
    main()
