"""Exercise an explicit GradMAP checkpoint resume in separate invocations."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
import sageflex
from sageflex.algorithms import gradmap
from sageflex.algorithm_tools.artifacts import RunBundle, load_checkpoint, read_metrics
from benchmarks.multi_gpu.probe import compare, write_report


def latest(run):
    return max((run / "checkpoints").glob("resume_*.msgpack"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("save", "resume", "compare"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--saved", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = sageflex.load_config(args.config)
    if args.mode == "save":
        existing = set(Path(config.runs_directory).glob("*"))
        update_chunk = gradmap._update_chunk
        calls = 0

        def stop_after_saved_updates(*operands, **keywords):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return update_chunk(*operands, **keywords)

        gradmap._update_chunk = stop_after_saved_updates
        try:
            sageflex.train(config)
        except KeyboardInterrupt:
            assert calls == 3
        finally:
            gradmap._update_chunk = update_chunk
        created, = set(Path(config.runs_directory).glob("*")) - existing
        assert latest(created).stem == "resume_00000002"
        write_report(args.output / "saved.json", {"phase": "checkpoint-saved",
            "run_directory": str(created), "saved_updates": 2,
            "scope": "Intentional test stop after an ordinary saved checkpoint; no recovery mechanism added."})
    elif args.mode == "resume":
        saved = json.loads(args.saved.read_text())
        with jax.log_compiles(True):
            training = sageflex.train(config, resume_from=saved["run_directory"])
        assert training.completed_updates == config.dual_updates * config.policy_updates_per_dual_update
        write_report(args.output / "resumed.json", {"phase": "complete",
            "run_directory": str(training.run_directory), "completed_updates": training.completed_updates})
    else:
        reference = Path(json.loads(args.reference.read_text())["run_directory"])
        observed = Path(json.loads(args.saved.read_text())["run_directory"])
        assert RunBundle.open(reference).identity == RunBundle.open(observed).identity
        with sageflex.build_experiment(config, purpose="training", config_path=args.config) as runtime:
            template = runtime.learner.initialize(jax.random.PRNGKey(config.seed))
            checkpoints = []
            for run in (reference, observed):
                bundle = RunBundle.open(run)
                checkpoints.append(load_checkpoint(latest(run), expected_identity=bundle.identity,
                    deserialize_learner=lambda payload: runtime.learner.restore_state(template, payload)))
            differences = compare(checkpoints[0].learner_state, checkpoints[1].learner_state)
            assert all(d["matches"] for d in differences)
            assert checkpoints[0].runner == checkpoints[1].runner
            assert checkpoints[0].episode_schedule == checkpoints[1].episode_schedule
            assert checkpoints[0].normalization == checkpoints[1].normalization
            expected_records, actual_records = [list(read_metrics(run / "metrics.jsonl"))
                                                 for run in (reference, observed)]
            assert len(expected_records) == len(actual_records)
            for expected, actual in zip(expected_records, actual_records, strict=True):
                assert (expected.kind, expected.split, expected.step, expected.sample_count,
                        expected.seed, expected.episode_ids) == (
                    actual.kind, actual.split, actual.step, actual.sample_count,
                    actual.seed, actual.episode_ids)
                assert expected.metrics.keys() == actual.metrics.keys()
                np.testing.assert_allclose(list(actual.metrics.values()), list(expected.metrics.values()), rtol=8e-5, atol=8e-6)
            write_report(args.output / "resume-comparison.json", {"phase": "complete",
                "full_state_differences": differences, "runner_and_episode_schedule_match": True,
                "all_scientific_metrics_match": True, "reference": str(reference), "resumed": str(observed)})


if __name__ == "__main__":
    main()
