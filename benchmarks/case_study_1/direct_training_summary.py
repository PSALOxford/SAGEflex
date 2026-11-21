"""Aggregate paired solver training runs after checking episodes, updates and policy changes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, destination, partial=False):
    destination.mkdir(parents=True, exist_ok=True)
    original = {}
    singles = []
    episodes = []
    for path in sorted((root / "training").glob("*/result.json")):
        report = json.loads(path.read_text())
        if report["phase"] != "complete":
            continue
        job = report["job"]
        env, algorithm, method, seed = job["environment"], job["algorithm"], job["method"], job["seed"]
        batches = [x["episodes"] for x in report["updates"]]
        assert len(batches) == job["updates"] and all(len(b) == job["envs"] for b in batches)
        assert set(report["train_ids"]).isdisjoint(report["test_ids"])
        assert max(report["train_ids"]) < min(report["test_ids"])
        assert all(day in report["train_ids"] for batch in batches for day in batch)
        assert report["policy_hashes"]["initial"] != report["policy_hashes"]["final"]
        key = env, algorithm, seed
        if key in original:
            paired_job, paired_report = original[key]
            assert [b["episodes"] for b in paired_report["updates"]] == batches
            for field in ("network", "agents", "updates", "envs", "seed", "order_seed", "evaluation_seed", "evaluation_days"):
                assert job[field] == paired_job[field]
            for field in ("test_ids", "train_ids", "dataset_sha256", "metric_names", "driver_sha256"):
                assert report[field] == paired_report[field]
        original[key] = job, report
        first = report["updates"][0]
        warm = report["updates"][1:]
        seconds = median(x["end_to_end_s"] for x in warm)
        expected_days = report["test_ids"][:job["evaluation_days"]]
        for stage in ("initial", "final"):
            ev = report["evaluation"][stage]
            assert [e["source_block_id"] for e in ev["episodes"]] == expected_days
            assert ev["aggregate"]["step_count"] == len(expected_days) * 96
            assert all(e["step_count"] == 96 for e in ev["episodes"])
            for day in ev["episodes"]:
                episodes.append(dict(environment=env, algorithm=algorithm, method=method, seed=seed,
                                     stage=stage, source_block_id=day["source_block_id"],
                                     episode_return=day["episode_return"], economic_cost=day["economic_cost"],
                                     normalized_violation=day["normalized_constraint_violation"],
                                     solver_failures=day["solvers"]["network"]["failure_count"]))
        ini = report["evaluation"]["initial"]["aggregate"]
        final = report["evaluation"]["final"]["aggregate"]
        metrics = dict(zip(report["metric_names"], np.array([x["metrics"] for x in report["updates"]]).T, strict=True))
        assert all(np.isfinite(s).all() for s in metrics.values())
        assert all(np.isfinite(final[v]) for v in ("episode_return_mean", "economic_cost_mean", "normalized_constraint_violation_mean"))
        singles.append(dict(environment=env, network=job["network"], algorithm=algorithm, method=method,
            seed=seed, updates=len(batches), env_steps=job["updates"] * job["envs"] * 96,
            test_days=len(expected_days), setup_s=report["setup_s"], first_update_s=first["end_to_end_s"],
            warm_update_s=seconds, warm_env_steps_per_s=job["envs"]*96/seconds,
            total_update_s=sum(x["end_to_end_s"] for x in report["updates"]),
            initial_return=ini["episode_return_mean"], final_return=final["episode_return_mean"],
            return_change=final["episode_return_mean"]-ini["episode_return_mean"],
            initial_cost=ini["economic_cost_mean"], final_cost=final["economic_cost_mean"],
            normalized_violation=final["normalized_constraint_violation_mean"],
            max_train_network_violation=max(float(np.max(metrics["vio_"+name]))
                                            for name in final["global_constraints"]),
            final_network_violation_events=sum(c["violation_events"] for c in final["global_constraints"].values()),
            test_solver_failures=final["solvers"]["network"]["failure_count"],
            test_solver_observations=final["solvers"]["network"]["observation_count"],
            max_invalid_grad_fraction=float(max(metrics["invalid_environment_gradient_fraction"])) if algorithm=="GradMAP" else None,
            max_rejected_grad_fraction=float(max(metrics["rejected_environment_gradient_fraction"])) if algorithm=="GradMAP" else None,
            initial_policy_sha256=report["policy_hashes"]["initial"], final_policy_sha256=report["policy_hashes"]["final"],
            raw_path=str(path.relative_to(root))))
    if not partial:
        assert len(singles) == 36
    if not singles:
        return
    write_table(destination / "training-per-seed.csv", singles)
    write_table(destination / "held-out-episodes.csv", episodes)
    groups = defaultdict(list)
    for row in singles:
        groups[row["environment"], row["algorithm"], row["method"]].append(row)
    combined = []
    paired = []
    for (env, algorithm, method), rows in sorted(groups.items()):
        if not partial:
            assert sorted(r["seed"] for r in rows) == [42, 43, 44]
        rate = median(r["warm_env_steps_per_s"] for r in rows)
        updates = median(r["warm_update_s"] for r in rows)
        returns = [r["final_return"] for r in rows]
        combined.append(dict(environment=env, network=rows[0]["network"], algorithm=algorithm, method=method,
            seeds=len(rows), median_first_update_s=median(r["first_update_s"] for r in rows),
            median_warm_update_s=updates, median_warm_env_steps_per_s=rate,
            median_total_update_s=median(r["total_update_s"] for r in rows),
            mean_initial_return=mean(r["initial_return"] for r in rows), mean_final_return=mean(returns),
            sd_final_return=stdev(returns) if len(returns)>1 else None,
            mean_final_cost_gbp=mean(r["final_cost"] for r in rows),
            sd_final_cost_gbp=stdev(r["final_cost"] for r in rows) if len(rows)>1 else None,
            mean_final_normalized_violation=mean(r["normalized_violation"] for r in rows),
            max_train_network_violation=max(r["max_train_network_violation"] for r in rows),
            total_final_network_violation_events=sum(r["final_network_violation_events"] for r in rows),
            total_final_pf_failures=sum(r["test_solver_failures"] for r in rows),
            total_final_pf_observations=sum(r["test_solver_observations"] for r in rows),
            max_invalid_grad_fraction=max(r["max_invalid_grad_fraction"] for r in rows) if algorithm=="GradMAP" else None,
            max_rejected_grad_fraction=max(r["max_rejected_grad_fraction"] for r in rows) if algorithm=="GradMAP" else None))
        if method != "native_gpu":
            native = {r["seed"]:r for r in groups.get((env,algorithm,"native_gpu"), ())}
            for r in rows:
                if r["seed"] in native:
                    n=native[r["seed"]]
                    paired.append(dict(environment=env, algorithm=algorithm, reference=method, seed=r["seed"],
                        speedup_native_over_reference=r["warm_update_s"]/n["warm_update_s"],
                        same_initial_policy_bytes=n["initial_policy_sha256"]==r["initial_policy_sha256"],
                        native_minus_reference_initial_return=n["initial_return"]-r["initial_return"],
                        native_minus_reference_return=n["final_return"]-r["final_return"],
                        native_minus_reference_cost_gbp=n["final_cost"]-r["final_cost"],
                        native_minus_reference_violation=n["normalized_violation"]-r["normalized_violation"]))
    write_table(destination / "training-comparison.csv", combined)
    if paired:
        write_table(destination / "paired-training-differences.csv", paired)
    return singles, combined, paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    summarize(args.run.resolve(), args.output.resolve(), args.partial)
