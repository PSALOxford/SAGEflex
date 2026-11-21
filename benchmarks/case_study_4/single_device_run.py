"""Debug training-day feeder stress, then run the complete public GradMAP budget."""

import argparse
import gc
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import sageflex
from sageflex.algorithm_tools.rollout import slice_episode_step
from benchmarks.case_study_4.fixed_actions import evaluate_fixed_actions


def naive_training_day(env, profiles):
    """Keep all agents together and retain actual voltage ranges and violations."""
    nominal = env.initial_state_arrays(use_random_perturbation=False)
    state, _ = env.reset_env(jax.random.PRNGKey(17162), slice_episode_step(profiles, 0), nominal)

    @jax.jit
    def run(initial_state, episode):
        def step(current, index):
            next_state, timestep, telemetry = env.step_arrays_with_telemetry(
                jax.random.fold_in(jax.random.PRNGKey(27162), index), current,
                jnp.zeros(env.num_agents, dtype=jnp.float32),
                slice_episode_step(episode, jnp.minimum(index + 1, env.episode_length - 1)))
            return next_state, dict(
                voltage_min=jnp.stack([next_state.v_min_A, next_state.v_min_B, next_state.v_min_C]),
                voltage_max=jnp.stack([next_state.v_max_A, next_state.v_max_B, next_state.v_max_C]),
                voltage_violation=timestep.constraints.raw_global_violations['voltage_pu'],
                voltage_normalized=timestep.constraints.normalised_global_violations['voltage'],
                cost=jnp.sum(timestep.costs.raw_agent) + timestep.costs.raw_global_extra,
                converged=telemetry['network_solver_converged'], terminated=timestep.terminated,
                substation_kW=next_state.substation_p_kW)
        return jax.lax.scan(step, initial_state, jnp.arange(env.episode_length))[1]
    return jax.device_get(run(state, profiles))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--feeders',type=int,default=1)
    parser.add_argument('--batch',type=int,default=5)
    parser.add_argument('--debug-only',action='store_true')
    args=parser.parse_args()
    output=args.output.absolute();output.mkdir(parents=True)
    config_path=output/'config.py'
    config_path.write_text('from benchmarks.case_study_4.single_device import single_device_config\n'
        f'config=single_device_config(feeders={args.feeders},batch={args.batch},runs_directory={str(output / "runs")!r})\n')
    config=sageflex.load_config(config_path)
    started=time.perf_counter()
    plan=dict(phase='construction',started_utc=datetime.now(timezone.utc).isoformat(),
        feeders=args.feeders,agents_per_feeder=8500,agents=8500*args.feeders,
        capacity_scale=.012*100000/8500,global_batch=args.batch,
        source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in ('single_device.py','single_device_run.py')},
        debug_training_days=[0,60,120,180,240,300,364],
        cost_difference_definition='GradMAP minus naive in GBP/day; lower is better.',
        scope='Single-device training-only stress check before fresh200/K80GradMAP and final31heldoutdays; no test-driven configuration selection.')
    workflow=output/'workflow.json'
    def save(): workflow.write_text(json.dumps(plan,indent=2)+'\n')
    save()
    with sageflex.build_experiment(config,purpose='evaluation',config_path=config_path) as runtime:
        env=runtime.environment;provider=runtime.episode_provider
        plan.update(phase='training_day_debug',construction_seconds=time.perf_counter()-started,
                    physical_devices=env.num_devices,controllable_devices=env.num_controllable_devices)
        save()
        print(f'Constructed {env.num_agents} agents / {env.num_devices} devices',flush=True)
        assert env.num_agents==env.num_devices==env.num_controllable_devices
        diagnostics=[]
        for day in plan['debug_training_days']:
            episode=provider.get_episode(split='train',index=day)
            records=naive_training_day(env,episode.profiles)
            np.savez_compressed(output/f'naive-training-day-{day}.npz',**records)
            summary=dict(source_day=day,cost=float(np.sum(records['cost'],dtype=np.float64)),
                voltage_min=float(np.min(records['voltage_min'])),voltage_max=float(np.max(records['voltage_max'])),
                voltage_violating_steps=int(np.count_nonzero(records['voltage_violation']>1e-8)),
                voltage_violation_sum=float(np.sum(records['voltage_violation'],dtype=np.float64)),
                all_converged=bool(np.all(records['converged'])))
            diagnostics.append(summary);plan['debug_days']=diagnostics;save()
            print(json.dumps(summary),flush=True)
            assert summary['all_converged']
        if not args.debug_only:
            plan['phase']='naive_final_test';save()
            (output/'naive').mkdir()
            evaluate_fixed_actions(config,runtime,output/'naive',pilot=False)
    if not args.debug_only:
        del runtime, env, provider, episode, records
        jax.clear_caches()
        gc.collect()
        plan['phase']='gradmap_training';save()
        training = sageflex.train(config, config_path=str(config_path))
        sageflex.evaluate(training.run_directory, nominal_reset=True)
        plan['run_directory'] = str(training.run_directory)
    plan.update(phase='complete',total_seconds=time.perf_counter()-started);save()


if __name__=='__main__':
    main()
