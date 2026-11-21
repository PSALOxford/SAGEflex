"""Measure raw full-state trajectory derivatives through public array physics."""

import argparse
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from sageflex.algorithm_tools.rollout import episode_next_time_indices, slice_episode_step
from benchmarks.case_study_3.configuration import learning_config


EPSILONS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)


def audit_fleet():
    """Declare three independent controls with a readable interior battery point."""
    controls = [dict(type='battery', capacity=10., max_power=2., end_soc_target=5.,
                     use_nonlinear_efficiency=False),
                dict(type='heat_pump', p_rated=5.6, c_th=2., r_th=5., cop=2.25,
                     theta_r=20., end_temp_target=20., deadband=1.),
                dict(type='gen', p_min=0., p_max=5., ramp_up=.5, ramp_down=.5)]
    return [dict(agent_name=f'agent_{index}', devices=[dict(control, device_name=control['type']),
        dict(type='demand', device_name='demand', peak_power_kW=2.),
        dict(type='solar', device_name='solar', peak_power_kW=1.)])
        for index, control in enumerate(controls)]


def gradient_config(*, environment, steps, power_flow, derivative, runs_directory):
    """Keep the audit fixture distinct from the actual learning scenario."""
    configuration = learning_config(environment=environment, method='gradmap_k1',
        agents=3, fleet=audit_fleet(), batch=1, steps=steps, updates=1, seed=7,
        learning_rate=5e-4, runs_directory=runs_directory, network='ieee13',
        solver='native_bicgstab' if power_flow == 'explicit_zbus' else 'sparsax_klu',
        distribution_power_flow=power_flow,
        distribution_derivative=derivative)
    if environment != 'hems':
        parameters = configuration['environment_options']['environment_parameters']
        # These narrow voltage limits activate network sensitivities in an audit
        # fixture; they do not replace the declared learning scenario.
        configuration['environment_options']['environment_parameters'] = replace(
            parameters, v_min=1.01, v_max=1.011)
    return configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment', choices=('hems', 'distnet', 'coupled'), required=True)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--objective', choices=('constrained_cost', 'terminal_battery', 'meter_voltage'),
                        default='constrained_cost')
    parser.add_argument('--power-flow', choices=('implicit_zbus', 'explicit_zbus'), default='implicit_zbus')
    parser.add_argument('--derivative', choices=('implicit', 'unrolled'), default='implicit')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config_path = args.output/'config.py'
    options = dict(environment=args.environment, steps=args.steps, power_flow=args.power_flow,
                   derivative=args.derivative, runs_directory=str(args.output/'unused'))
    config_path.write_text('from benchmarks.case_study_3.trajectory import gradient_config\n\n'
                          'config = gradient_config(**'+repr(options)+')\n')
    config = sageflex.load_config(config_path)
    with closing(sageflex.build_episode_provider(
        config, purpose='training', config_path=config_path,
    )) as provider:
        env = sageflex.build_environment(config, data_split='train', episode_provider=provider)
        episode = provider.get_episode(split='train', index=0)
        profiles = episode.profiles
        reset_key = jax.random.PRNGKey(610)
        keys = jax.random.split(jax.random.PRNGKey(611), args.steps)
        initial, _ = env.reset_env(reset_key, slice_episode_step(profiles, 0),
                                  env.initial_state_arrays(use_random_perturbation=False))
        next_indices = episode_next_time_indices(num_steps=args.steps, episode_length=args.steps)
        battery_row = int(env.mapping.controllable_device_indices[0])
        battery_command = .2 if args.objective == 'meter_voltage' else .01
        commands = jnp.tile(jnp.asarray([battery_command, -.8, -.8], dtype=jnp.float32), (args.steps, 1))
        def requested_power(commands):
            return jax.vmap(lambda command: env.decode_actions_to_requested_power(
                {name: command[row:row+1] for row, name in enumerate(env.agents)}))(commands)
        nominal_requested = requested_power(commands)
        agent_names = tuple(env.agent_constraint_names)
        global_names = tuple(env.global_constraint_names)

        def objective(actions, probe):
            def step(state, inputs):
                command, key, next_index = inputs
                next_state, time_step, converged = env.step_arrays(key, state, command,
                    slice_episode_step(profiles, next_index), adjoint_diagnostic=probe)
                constraints = time_step.constraints
                agent_totals = jnp.stack([jnp.sum(jnp.where(
                    constraints.agent_applicability[name],
                    constraints.normalised_agent_violations[name], 0.)) for name in agent_names])
                global_totals = jnp.stack([jnp.where(constraints.global_applicability[name],
                    constraints.normalised_global_violations[name], 0.) for name in global_names])
                agent_weights = jnp.asarray([config.constraint_penalties[name] for name in agent_names],
                                           dtype=jnp.float32)
                global_weights = jnp.asarray([config.constraint_penalties[name] for name in global_names],
                                            dtype=jnp.float32)
                loss = (-1000.*jnp.sum(time_step.rewards)
                        + jnp.dot(agent_weights, agent_totals)
                        + env.num_agents*jnp.dot(global_weights, global_totals))
                records = dict(loss=loss, converged=converged,
                    terminated=time_step.terminated, truncated=time_step.truncated,
                    agent_violations=agent_totals, global_violations=global_totals,
                    agent_margins=constraints.raw_agent_margins,
                    global_margins=constraints.raw_global_margins)
                if args.objective == 'meter_voltage':
                    # This fixture has eight observations per agent. Component7
                    # is the first meter's public voltage observation, not an extremum.
                    records['meter_voltage_observation'] = time_step.observations[7]
                return next_state, records

            final, records = jax.lax.scan(step, initial, (actions, keys, next_indices))
            if args.objective == 'terminal_battery':
                scalar = final.stored_energy_kWh[battery_row]
            elif args.objective == 'meter_voltage':
                scalar = jnp.sum(records['meter_voltage_observation'])
            else:
                scalar = jnp.sum(records['loss'])
            return scalar, records

        forward = jax.jit(objective)
        (nominal, nominal_records), (gradient, anomaly) = jax.block_until_ready(
            jax.jit(jax.value_and_grad(objective, argnums=(0, 1), has_aux=True))(
                commands, jnp.float32(0.)))
        random = np.random.default_rng(612)
        directions = [random.choice([-1., 1.], size=commands.shape).astype(np.float32) for _ in range(2)]
        early = np.zeros(commands.shape, dtype=np.float32)
        early[0, 0] = 1.
        directions.append(early)
        directions = [direction/np.linalg.norm(direction) for direction in directions]
        rows = []
        for index, direction in enumerate(directions):
            ad = float(np.sum(np.asarray(gradient, dtype=np.float64)*direction, dtype=np.float64))
            for epsilon in EPSILONS:
                plus_actions = commands+jnp.float32(epsilon)*direction
                minus_actions = commands-jnp.float32(epsilon)*direction
                positive, positive_records = jax.block_until_ready(forward(plus_actions, jnp.float32(0.)))
                negative, negative_records = jax.block_until_ready(forward(minus_actions, jnp.float32(0.)))
                fd = (float(positive)-float(negative))/(2*epsilon)
                valid = all(bool(np.all(record['converged'])) and not bool(np.any(record['terminated']))
                            for record in (nominal_records, positive_records, negative_records))
                margin_signs_match = all(np.array_equal(np.asarray(a)>0, np.asarray(b)>0)
                    for section in ('agent_margins', 'global_margins')
                    for side in (positive_records, negative_records)
                    for a, b in zip(jax.tree.leaves(nominal_records[section]),
                                    jax.tree.leaves(side[section]), strict=True))
                rows.append(dict(direction=index, epsilon=epsilon, AD=ad, FD=fd,
                    nominal=float(nominal), positive=float(positive), negative=float(negative),
                    signed_difference=ad-fd, absolute_difference=abs(ad-fd),
                    relative_difference=abs(ad-fd)/max(abs(ad), abs(fd)) if ad or fd else 0.,
                    forward_valid=valid, signed_margin_active_sets_equal=margin_signs_match,
                    requested_power_signs_equal=all(np.array_equal(
                        np.sign(np.asarray(nominal_requested)),
                        np.sign(np.asarray(requested_power(perturbed))))
                        for perturbed in (plus_actions, minus_actions)),
                    actual_positive_perturbation_norm=float(np.linalg.norm(np.asarray(plus_actions-commands))),
                    actual_negative_perturbation_norm=float(np.linalg.norm(np.asarray(minus_actions-commands)))))
        arrays = dict(commands=np.asarray(commands), requested_power_kW=np.asarray(nominal_requested),
            directions=np.asarray(directions),
            raw_gradient=np.asarray(gradient), reset_key=np.asarray(reset_key), step_keys=np.asarray(keys))
        for index, leaf in enumerate(jax.tree.leaves((initial, profiles, nominal_records))):
            arrays[f'input_and_nominal_{index}'] = np.asarray(leaf)
        replay_state = initial
        solver_telemetry = []
        for index in range(args.steps):
            replay_state, _, telemetry = env.step_with_telemetry(keys[index], replay_state,
                {name: commands[index, row:row+1] for row, name in enumerate(env.agents)},
                slice_episode_step(profiles, next_indices[index]))
            solver_telemetry.append({name: to_json_value(np.asarray(measurement))
                for name, measurement in telemetry.items() if '_solver_' in name})
        np.savez(args.output/'arrays.npz', **arrays)
        report = dict(environment=args.environment, steps=args.steps, objective=args.objective,
            power_flow=args.power_flow, derivative=args.derivative, scope='Raw derivative audit; no gradient cleaning.',
            action_units='Dimensionless public continuous commands; each device performs its public decoding.',
            voltage_objective='Sum of first meter voltage observation over time, normalized public observation units.',
            reporting_arithmetic='Production float32 actions/gradients; host float64 dot and central subtraction.',
            initial_state='Nominal public initial state; complete state carried through every step.',
            raw_gradient_finite=bool(np.isfinite(gradient).all()), adjoint_probe_cotangent=float(anomaly),
            nominal_solver_telemetry=solver_telemetry,
            configuration_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
            benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            project_local_source_sha256=dict(config._loaded_source_hashes),
            source_block_id=episode.metadata.source_block_id, runtime=capture_runtime_provenance(),
            arrays_sha256=hashlib.sha256((args.output/'arrays.npz').read_bytes()).hexdigest(), rows=rows)
        (args.output/'result.json').write_text(json.dumps(to_json_value(report), indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(environment=args.environment, raw_gradient_finite=report['raw_gradient_finite'],
            adjoint_probe_cotangent=report['adjoint_probe_cotangent'], rows=len(rows))))


if __name__ == '__main__':
    main()
