"""Compare synchronized GPU and KLU learner updates on a fixed prefix of matched episodes."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

ALGORITHMS = ("IPPO", "GradMAP")
METHODS = ("native_gpu", "cudss_gpu", "klu_cpu")
NETWORKS = ("ieee123", "case118")
WIDTHS = (1, 500)


def schedule_hash(episodes):
    return sha256(np.asarray(episodes, dtype="<i4").tobytes()).hexdigest()

GPU1 = "GPU-local"
WARM_UPDATES = tuple(range(2, 7))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def held_out(report, folder, condition):
    if report["phase"] != "complete":
        return []
    assert sha256((folder/"final-policy.msgpack").read_bytes()).hexdigest() == report["policy_hashes"]["final"]
    rows = []
    for stage in ("initial", "final"):
        measured = report["evaluation"][stage]
        episodes, aggregate = measured["episodes"], measured["aggregate"]
        assert [x["source_block_id"] for x in episodes] == report["test_ids"][:8]
        assert all(x["step_count"] == 96 for x in episodes) and max(report["train_ids"]) < min(report["test_ids"])
        for field, summary in (("episode_return", "episode_return_mean"), ("economic_cost", "economic_cost_mean"),
                               ("normalized_constraint_violation", "normalized_constraint_violation_mean")):
            np.testing.assert_allclose(mean(x[field] for x in episodes), aggregate[summary], rtol=2e-10, atol=1e-10)
        rows.append(dict(**condition, stage=stage, training_updates=0 if stage=="initial" else len(report["updates"]),
                         held_out_days=len(episodes), observed_steps=aggregate["solvers"]["network"]["observation_count"],
                         failed_solves=aggregate["solvers"]["network"]["failure_count"],
                         mean_return=aggregate["episode_return_mean"], mean_cost_gbp=aggregate["economic_cost_mean"],
                         mean_normalized_violation=aggregate["normalized_constraint_violation_mean"], run_family=folder.parent.name))
    return rows


def summarize(root, destination, *, partial=False):
    destination.mkdir(parents=True, exist_ok=True)
    expected_driver = json.loads((root/"measurement-sources.json").read_text())["benchmarks/case_study_1/direct_training.py"]
    scheduled_stops = json.loads((root/"time-limit.json").read_text())["CPU_early_stop"]
    speeds, samples, policies, statuses, comparisons, historical, replays = [], [], [], [], [], [], []
    schedules, grouped = {}, {}
    for network, width, algorithm, method in product(NETWORKS, WIDTHS, ALGORITHMS, METHODS):
        name = f"{network}-b{width}-{algorithm}-{method}"
        gpu = method != "klu_cpu"
        folder = root/("learning-gpu1" if gpu else "training")/name
        condition = dict(network=network, parallel_envs=width, algorithm=algorithm, method=method)
        raw = folder/"result.json"
        if not raw.exists():
            statuses.append(dict(**condition, actual_updates=0, requested_updates=6 if gpu else 200,
                                 status="unmeasured", complete_policy=False))
            continue
        report = json.loads(raw.read_text())
        job, updates = report["job"], report["updates"]
        endfile = folder/"exit.json"
        outcome = json.loads(endfile.read_text()) if endfile.exists() else {}
        assert (job["network"],job["envs"],job["algorithm"],job["method"]) == (network,width,algorithm,method)
        assert job["seed"]==42 and job["agents"]==1000 and job["order_seed"]==1241 and job["evaluation_seed"]==12345
        assert job["fleet"] == ("ieee123_mixed" if network=="ieee123" else "battery")
        assert report["driver_sha256"] == expected_driver and len(report["affinity"]) == 8
        assert report["launch_options"]["SPARSAX_NUM_THREADS"]=="1"
        if gpu:
            assert job["updates"]==6 and "RTX A6000" in report["device"] and report["backend"]=="gpu"
            assert report["launch_options"]["TF_GPU_ALLOCATOR"]=="cuda_malloc_async"
            if outcome:
                assert outcome["device_uuid"]==GPU1
        else:
            assert job["updates"]==200 and report["backend"]=="cpu"
        if name in scheduled_stops:
            assert outcome["exit_code"]==-15 and len(updates)==scheduled_stops[name]["complete_updates_saved"]
            status = "stopped_at_user_time_limit"
        elif report["phase"]=="complete":
            assert len(updates)==job["updates"]
            status = "complete"
        else:
            status = outcome.get("reason",report["phase"])
        statuses.append(dict(**condition,actual_updates=len(updates),requested_updates=job["updates"],
                             status=status,complete_policy=report["phase"]=="complete"))
        policies.extend(held_out(report,folder,condition))
        if len(updates)<6 or outcome.get("reason")=="other_active_gpu_process":
            continue
        first_six = updates[:6]
        assert report["episode_steps"]==96 and report["hidden_dims"]==[16]
        ids = np.asarray([u["episodes"] for u in first_six],dtype=np.int32)
        assert ids.shape==(6,width) and np.isin(ids,report["train_ids"]).all()
        signature = (schedule_hash(ids),report["dataset_sha256"],tuple(report["train_ids"]))
        assert schedules.setdefault((network,width),signature)==signature
        metrics = np.asarray([u["metrics"] for u in first_six])
        assert np.isfinite(metrics).all()
        replay_folder = root/"learning-cpu-policy"/name
        if not gpu and (replay_folder/"exit.json").is_file():
            replay = json.loads((replay_folder/"result.json").read_text())
            if replay["phase"] == "complete":
                assert (replay["driver_sha256"],replay["dataset_sha256"],replay["metric_names"]) == (
                    expected_driver,report["dataset_sha256"],report["metric_names"])
                assert len(replay["updates"]) == replay["job"]["updates"] == 6 and replay["backend"]=="cpu"
                assert all(job[k]==replay["job"][k] for k in job if k not in ("output","updates"))
                np.testing.assert_array_equal(ids,[u["episodes"] for u in replay["updates"]])
                numbers=np.asarray([u["metrics"] for u in replay["updates"]])
                np.testing.assert_allclose(numbers,metrics,rtol=2e-6,atol=2e-7)
                policies.extend(held_out(replay,replay_folder,condition))
                replays.append(dict(**condition,completed_updates=6,schedule_sha256=signature[0],
                                    maximum_absolute_metric_difference=float(np.max(np.abs(numbers-metrics))),
                                    identical_training_metrics=bool(np.array_equal(numbers,metrics))))
        elapsed = []
        for i in WARM_UPDATES:
            update = first_six[i-1]
            t = update["end_to_end_s"]
            assert t>0 and np.isclose(update["input_s"]+update["update_s"], t,rtol=1e-10)
            elapsed.append(t)
            samples.append(dict(**condition, update=i, input_s=update["input_s"], learner_s=update["update_s"],
                                full_update_s=t, episode_ids_sha256=schedule_hash(ids[i-1])))
        typical = median(elapsed)
        returns = metrics[:,report["metric_names"].index("episode_return_mean")]
        speed = dict(**condition, hardware=report["device"], available_complete_updates=len(updates), seed=42, agents=1000,
                     timed_updates="2-6", warm_samples=5, steps_each=96*width, first_update_s=first_six[0]["end_to_end_s"],
                     median_seconds=typical, min_seconds=min(elapsed), max_seconds=max(elapsed), env_steps_s=96*width/typical,
                     six_update_schedule_sha256=signature[0], last_training_batch_return=float(returns[-1]),
                     mean_timed_training_batch_return=float(returns[1:].mean()), raw_report=str(raw.relative_to(root)),
                     raw_sha256=sha256(raw.read_bytes()).hexdigest())
        speeds.append(speed)
        grouped.setdefault((network,width,algorithm),{})[method] = speed, elapsed
    for (network,width,algorithm), group in grouped.items():
        if "klu_cpu" not in group:
            continue
        cpu, cpu_samples = group["klu_cpu"]
        for method in ("native_gpu","cudss_gpu"):
            if method not in group:
                continue
            gpu, gpu_samples = group[method]
            ratios = [c/g for c,g in zip(cpu_samples,gpu_samples,strict=True)]
            comparisons.append(dict(network=network, parallel_envs=width,algorithm=algorithm,method=method,
                                    klu_median_s=cpu["median_seconds"],gpu_median_s=gpu["median_seconds"],
                                    speedup_over_klu=cpu["median_seconds"]/gpu["median_seconds"],
                                    faster_updates=sum(r>1 for r in ratios), paired_updates=len(ratios),
                                    smallest_paired_speedup=min(ratios),largest_paired_speedup=max(ratios)))
    for raw in sorted((root/"training").glob("*-b1-*/result.json")):
        r=json.loads(raw.read_text())
        if r["phase"]!="complete" or len(r["updates"])!=200:
            continue
        j = r["job"]
        historical.append(dict(network=j["network"],algorithm=j["algorithm"],method=j["method"],hardware=r["device"],
                               completed_updates=200,warm_samples=199,warm_median_s=median(u["end_to_end_s"] for u in r["updates"][1:]),
                               final_mean_return=r["evaluation"]["final"]["aggregate"]["episode_return_mean"]))
    for filename,rows in (("matched-speed",speeds),("paired-updates",samples),("gpu-vs-klu",comparisons),
                          ("run-status",statuses),("held-out-policies",policies),("complete-200-update-runs",historical),
                          ("cpu-six-update-policy-checks",replays)):
        write_csv(destination/(filename+".csv"),rows)
    if not partial:
        assert (root/"learning-gpu1/queue-finished.json").exists()
        assert len(statuses)==24 and len(samples)==5*len(speeds) and len(historical)==8
    return speeds,comparisons,statuses,policies,historical


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    summarize(args.run.resolve(),args.output.resolve(),partial=args.partial)
