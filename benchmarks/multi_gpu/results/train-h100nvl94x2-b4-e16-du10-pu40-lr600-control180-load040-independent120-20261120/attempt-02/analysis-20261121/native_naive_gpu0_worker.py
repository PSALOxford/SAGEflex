"""Replay the assigned observed training-input interval on GPU0 with native direct solves."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.agents.batching import build_execution_groups
from sageflex.api import build_episode_provider, build_environment
from sageflex.algorithms.api import build_environment_metadata
from benchmarks.case_study_4.independent_feeders import IndependentFeederRuntime
from saved_training_profiles import SavedTrainingProfiles
from benchmarks.case_study_4.independent_feeders import fleet_sample_arrays
from sageflex.algorithm_tools.artifacts import (
    environment_metadata_document, fingerprint_json, write_json_document,
)
from sageflex.algorithm_tools.provenance import (
    capture_runtime_provenance, normalization_provenance, to_json_value,
)
from sageflex.env_tools.feeder import resolve_distribution_parameters
from benchmarks.case_study_4.paired_training import training_batch_keys
from benchmarks.case_study_4.independent_feeders import build_independent_runtime
from training_costs import accumulated_naive_rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--parallel-envs", type=int, default=16)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--first-update", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    recorded = json.loads((args.input / "million.json").read_text())
    config = sageflex.load_config(args.input / "config.py")
    base_config = sageflex.load_config(args.input / "base-config.py")
    assert recorded["physical_variant"]["controllable_capacity_multiplier"] == 1.8
    assert recorded["requested_updates"] == 400
    assert recorded["phase"] == "complete" and len(recorded["updates"]) == 400
    assert config.num_parallel_envs == 4 and config.episode_batch_size == 16
    samples=fleet_sample_arrays(config.agent_configs)
    with np.load(args.input/"fleet-sampling.npz") as saved_samples:
        for name in ("raw_capacity_or_power","battery_curves","local_net_index"):
            np.testing.assert_array_equal(samples[name],saved_samples[name])
    del samples
    original_parameters = config.environment_options["environment_parameters"]
    assert original_parameters.distribution_linear_solver == "spineax_cudss"
    configurations = []
    for original in (base_config, config):
        parameters = original.environment_options["environment_parameters"]
        cpu_parameters = replace(parameters, distribution_linear_solver="native_lu")
        before, after = asdict(parameters), asdict(cpu_parameters)
        assert {key for key in before if before[key] != after[key]} == {"distribution_linear_solver"}
        configurations.append(replace(original, environment_options={
            **original.environment_options, "environment_parameters":cpu_parameters}))
    base_config, config = configurations
    assert jax.default_backend() == "gpu"
    report = dict(first_update=args.first_update, final_update=args.updates,
        solver_override="Native GPU direct native_lu; all original physical parameters and recorded inputs unchanged",
        phase="construction", completed_updates=0, requested_updates=args.updates-args.first_update+1,
        training_B=4, training_E=16, naive_parallel_envs=args.parallel_envs,
        observed_training_updates=len(recorded["updates"]),
        scope="Assigned original400 observed training-input subset on GPU0; explicit B16 grouping, original365day saved preprocessing.",
        pairing_gate="Require all400actualsourceIDs, savednormalization and finallearnerRNG before pairing GradMAP minus naive.",
        cost_definition="Float32 JAX trajectory sum per episode and one float32 E16 mean, in GBP/day.",
        runtime=capture_runtime_provenance(),
        source_sha256={name: hashlib.sha256((args.input / name).read_bytes()).hexdigest()
            for name in ("million.json", "config.py", "base-config.py", "shared_weather.py")},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rollout_helper_sha256=hashlib.sha256(Path(__file__).with_name("training_costs.py").read_bytes()).hexdigest())
    def save():
        write_json_document(args.output / "result.json", report)
    save()
    started = time.perf_counter()
    base_provider = build_episode_provider(base_config, purpose="evaluation", config_path=args.input/"base-config.py")
    provider = SavedTrainingProfiles(config, base_provider, args.input)
    environment = build_environment(config, data_split="train", episode_provider=provider)
    with IndependentFeederRuntime(environment,provider,build_environment_metadata(environment)) as runtime:
        env, provider = runtime.environment, runtime.episode_provider
        assert env.num_agents == env.num_devices == 1020000
        assert env.episode_length == 96
        assert provider.dataset_identity.content_sha256 == recorded["dataset"]["content_sha256"]
        assert provider.metadata["effective_profile_plan"]["sha256"] == recorded["profile_mapping_sha256"]
        configured_parameters = config.environment_options["environment_parameters"]
        assert to_json_value(asdict(original_parameters)) == recorded["physical_variant"]["environment_parameters"]
        resolved_parameters = resolve_distribution_parameters(env, configured_parameters, config.network_name)
        assert asdict(env.environment_parameters) == asdict(resolved_parameters)
        report["replay_environment_fingerprint"] = fingerprint_json(environment_metadata_document(runtime.environment_metadata))
        report["original_environment_fingerprint"] = recorded["checkpoint_identity"]["environment_fingerprint"]
        report["environment_fingerprint_matches_legacy"] = report["replay_environment_fingerprint"] == report["original_environment_fingerprint"]
        report["normalization_fingerprint_matches_legacy"] = fingerprint_json(normalization_provenance(provider).to_document()) == recorded["checkpoint_identity"]["normalization_fingerprint"]
        normalization = provider.get_normalization_stats("train")
        np.savez_compressed(args.output / "normalization.npz", **normalization)
        train_ids = list(map(int, provider.get_split_episode_ids("train")))
        assert len(train_ids) == 365
        positions = {source_id: index for index, source_id in enumerate(train_ids)}
        iterator = provider.batches(split="train", batch_size=16,
            seed=config.training_episode_order_seed, shuffle=True, repeat=True)
        try:
            planned = [[int(episode.source_block_id) for episode in next(iterator).metadata]
                       for _ in range(400)]
            write_json_document(args.output / "planned-final-schedule.json", asdict(iterator.snapshot()))
        finally:
            iterator.close()
        for index, row in enumerate(recorded["updates"]):
            assert row["update"] == index+1 and row["source_block_ids"] == planned[index]
        write_json_document(args.output / "planned-inputs.json",
            dict(scope="Actual400recorded training batches; source IDs checked exactly.", source_block_ids=planned))
        groups = build_execution_groups(runtime.environment_metadata,
            tuple(None for _ in runtime.environment_metadata.agent_names))
        keys = training_batch_keys(config.seed, len(groups), 400, env.episode_length, 16)
        with np.load(args.input/'normalization.npz') as saved:
            for name, current in provider.get_normalization_stats('train').items():
                np.testing.assert_array_equal(current,saved[name])
        saved_rng=json.loads((args.input/'analysis-20261121/final-rng.json').read_text())
        assert saved_rng['update_count'] == 400
        report['final_rng_proof_sha256']=hashlib.sha256((args.input/'analysis-20261121/final-rng.json').read_bytes()).hexdigest()
        report['learner_sha256']=saved_rng['learner_sha256']
        np.testing.assert_array_equal(np.asarray(keys[-1][0]),saved_rng['rng'])
        replay = accumulated_naive_rollout(env, args.parallel_envs, 16)
        report.update(phase="naive_training_inputs", construction_seconds=time.perf_counter()-started,
            dataset=to_json_value(asdict(provider.dataset_identity)), agents=env.num_agents,
            execution_groups=len(groups), seed=config.seed,
            training_episode_order_seed=config.training_episode_order_seed,
            all_observed_training_sources_match=True,
            expected_final_retained_rng=np.asarray(keys[-1][0]).tolist(),
            normalization_sha256=hashlib.sha256((args.output / "normalization.npz").read_bytes()).hexdigest())
        report["preprocessing_source"] = "Restore original365day training statistics and saved physical bounds; source/mapping arrays verified exactly."
        save()
        if args.reference is not None:
            ids = planned[0]
            episodes = [provider.get_episode(split="train", index=positions[source_id]) for source_id in ids]
            profiles = jax.tree.map(lambda *arrays:jnp.stack(arrays), *(e.profiles for e in episodes))
            _, reset_keys, step_keys = keys[0]
            _, costs, records = jax.device_get(jax.block_until_ready(replay(profiles,reset_keys,step_keys)))
            np.savez_compressed(args.output/"reference-replay.npz",costs=costs,
                step_costs=records["cost"],active=records["active"],converged=records["converged"],
                source_ids=ids,reset_keys=np.asarray(reset_keys),step_keys=np.asarray(step_keys))
            with np.load(args.reference/"first-batch.npz") as reference:
                for name, observed in (("source_ids",ids),("reset_keys",reset_keys),("step_keys",step_keys),
                                       ("active",records["active"]),("converged",records["converged"])):
                    np.testing.assert_array_equal(np.asarray(observed), reference[name])
                np.testing.assert_allclose(costs,reference["costs"],rtol=3e-6,atol=.25)
                np.testing.assert_allclose(records["cost"],reference["step_costs"],rtol=3e-6,atol=.02)
                write_json_document(args.output/"native-batching-comparison.json",dict(passed=True,reference_path=str(args.reference),reference_solver="native_lu_B4",replay_solver="native_lu",keys_masks_sources_exact=True,episode_rtol=3e-6,episode_atol_GBP=.25,step_rtol=3e-6,step_atol_GBP=.02,
                    episode_max_absolute_difference=float(np.max(np.abs(costs-reference["costs"]))),
                    step_max_absolute_difference=float(np.max(np.abs(records["cost"]-reference["step_costs"])))))
            print("GPU0 native B16 / GPU1 native B4 matched reference batch passed",flush=True)
            args.reference = None
        with (args.output / "updates.jsonl").open("w") as stream:
            for index, (next_rng, reset_keys, step_keys) in enumerate(keys[args.first_update-1:args.updates], start=args.first_update-1):
                source_ids = planned[index]
                episodes = [provider.get_episode(split="train", index=positions[source_id])
                            for source_id in source_ids]
                assert [int(episode.metadata.source_block_id) for episode in episodes] == source_ids
                profiles = jax.tree.map(lambda *arrays: jnp.stack(arrays),
                                        *(episode.profiles for episode in episodes))
                if index == args.first_update-1:
                    report["phase"] = "compile_and_discarded_warmup"
                    save()
                    warmup_started = time.perf_counter()
                    warmed = jax.block_until_ready(replay(profiles, reset_keys, step_keys))
                    report["compile_and_warmup_seconds"] = time.perf_counter()-warmup_started
                    del warmed
                begin = time.perf_counter()
                mean_cost, costs, records = jax.block_until_ready(replay(profiles, reset_keys, step_keys))
                seconds = time.perf_counter()-begin
                mean_cost, costs, records = jax.device_get((mean_cost, costs, records))
                assert np.asarray(records["active"]).all() and np.asarray(records["converged"]).all()
                assert np.isfinite(costs).all()
                if index == args.first_update-1:
                    np.savez_compressed(args.output / "first-batch.npz", costs=costs,
                        step_costs=records["cost"], active=records["active"],
                        converged=records["converged"], source_ids=source_ids,
                        reset_keys=np.asarray(reset_keys), step_keys=np.asarray(step_keys))
                row = dict(update=index+1, source_block_ids=source_ids, naive_cost=float(mean_cost),
                    gradmap_cost=recorded['updates'][index]['metrics']['cost'],
                    cost_difference=recorded['updates'][index]['metrics']['cost']-float(mean_cost),
                    per_environment_naive_cost=np.asarray(costs).tolist(),
                    active_steps_per_environment=np.asarray(records["active"]).sum(axis=1).tolist(),
                    retained_next_rng=np.asarray(next_rng).tolist(), reset_keys=np.asarray(reset_keys).tolist(),
                    step_keys_sha256=hashlib.sha256(np.asarray(step_keys).tobytes()).hexdigest(), seconds=seconds)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                stream.flush()
                report.update(phase="naive_training_inputs", last_update=index+1, completed_updates=index-args.first_update+2,
                    completed_episodes=16*(index-args.first_update+2), elapsed_seconds=time.perf_counter()-started)
                save()
                print(json.dumps(dict(update=index+1, naive_cost=float(mean_cost), seconds=seconds)), flush=True)
        report.update(phase="complete", updates_sha256=hashlib.sha256(
            (args.output / "updates.jsonl").read_bytes()).hexdigest())
        save()


if __name__ == "__main__":
    main()

