"""Physical equivalence and current-limit semantics of multiple PV feeders."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.assignments import build_profile_requirements
from sageflex.networks.feeder_config import DistributionFeeder
from sageflex.networks.transmission import TransmissionNetwork
from sageflex.env_tools.feeder import build_coupled_network
from sageflex.envs.trans_distnet_env import EnvironmentParameters, TransDistNetEnv
from sageflex.networks.transmission_nr_sparse import (
    load_transmission_case,
    make_pv_connection_case,
)


def test_all_transmission_loads_can_be_replaced_by_feeders(verified_profile_data):
    case = load_transmission_case("case14")
    load_buses = tuple(
        int(bus[0]) for bus in case.bus if abs(bus[2]) + abs(bus[3]) > 0.0
    )
    agents = [
        {
            "agent_name": f"home_{bus}",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "storage",
                    "capacity": 6.0,
                    "max_power": 2.0,
                },
            ],
        }
        for bus in load_buses
    ]
    feeders = tuple(
        DistributionFeeder(f"feeder_{bus}", (f"home_{bus}",), bus, power_scale=1.0)
        for bus in load_buses
    )
    network_requirements = TransDistNetEnv.network_profile_requirements(
        SimpleNamespace(
            network_name="ieee13",
            environment_options={"distribution_feeders": feeders},
        )
    )
    assert tuple(req.schema.group for req in network_requirements) == (
        "distribution_demand",
    )
    with GrainEpisodeProvider(
        agent_configs=agents,
        profile_requirements=(
            *build_profile_requirements(agents),
            *network_requirements,
        ),
        profile_assignments={
            "path": verified_profile_data,
            "assignment": {
                "agents": "shared",
                "devices": {},
                "network": {"distribution_demand": "shared"},
            },
            "assignment_seed": 42,
        },
        episode_length=4,
        num_parallel_envs=1,
    ) as provider:
        env = TransDistNetEnv(
            agent_configs=agents,
            hours=1,
            dt=0.25,
            episode_provider=provider,
            distribution_feeders=feeders,
            environment_parameters=EnvironmentParameters(capacity_scale=1.0),
        )
        assert env.network.profile_requirements == network_requirements
        assert env.network.transmission.fixed_demand_indices.shape == (0,)
        episode = provider.get_episode(split="train", index=0)
        assert "transmission_demand" not in episode.profiles
        state, _ = env.reset(jax.random.key(4), episode.step(0))
        actions = {name: jnp.asarray([0.4], dtype=jnp.float32) for name in env.agents}
        _, timestep, telemetry = env.step_with_telemetry(
            jax.random.key(5),
            state,
            actions,
            episode.step(1),
        )
        assert not bool(timestep.terminated)
        assert bool(telemetry["transmission_solver_converged"])
        assert np.all(telemetry["feeder_converged"])
        assert np.isfinite(timestep.costs.raw_agent).all()


@pytest.mark.parametrize("network_seed", (42, 2**32 - 1))
def test_exact_feeder_batches_preserve_independent_physics_and_meter_order(
    network_seed,
):
    with pytest.raises(TypeError, match="integer bus ID"):
        TransmissionNetwork.create(connection_bus=(9.1, 9.9))
    # Interleaved membership and unequal counts exercise gather/scatter and the
    # exact-size groups, rather than accidentally relying on contiguous agents.
    names = ("a", "b", "c", "d", "e")
    feeders = (
        DistributionFeeder("north", ("e", "a"), 9, power_scale=2.0),
        DistributionFeeder("east", ("c",), 10, power_scale=3.0),
        DistributionFeeder("south", ("b", "d"), 14, power_scale=4.0),
    )
    network = build_coupled_network(
        distribution_kwargs=dict(
            network_name="ieee13",
            num_meters=5,
            seed=network_seed,
            v_min=0.95,
            v_max=1.05,
            i_limit=300.0,
            feeder_base_load_scale=0.2,
            meter_to_bus=[None] * 5,
            distribution_derivative="implicit",
        ),
        distribution_feeders=feeders,
        agent_names=names,
        transmission_case="case14",
        transmission_connection_bus=10,
        transmission_max_iterations=20,
        native_adjoint_tolerance=1e-2,
        native_adjoint_regularization=1e-5,
        transmission_power_scale=None,
        transmission_v_min=0.94,
        transmission_v_max=1.06,
        transmission_line_mva_limit=None,
        transmission_tolerance=1e-5,
    )
    assert network.feeder_groups == ((0, 2), (1,))
    targets = network.profile_requirements[0].targets
    assert targets[0].network_target_name.startswith("north/")
    assert targets[-1].network_target_name.startswith("south/")
    p = jnp.asarray([10.0, 30.0, 70.0, 80.0, 120.0], dtype=jnp.float32)
    q = p * 0.1
    profile = {
        "distribution_demand": {
            "demand": jnp.linspace(0.2, 0.7, len(targets), dtype=jnp.float32)
        },
        "transmission_demand": {
            "demand": jnp.full(
                network.transmission.fixed_demand_indices.shape, 0.4, dtype=jnp.float32
            )
        },
    }
    state = network.initial_solver_state()
    solved = jax.jit(network.solve_pf)(
        p,
        q,
        solver_state=state,
        fixed_demand_scale=profile["distribution_demand"]["demand"],
        transmission_demand_scale=profile["transmission_demand"]["demand"],
    )
    assert bool(solved.status.converged)
    assert network.transmission.connection_bus == (9, 10, 14)
    for index, distribution in enumerate(network.distributions):
        agents = network.meter_indices[index]
        independent = jax.jit(distribution.solve_pf)(
            p[agents],
            q[agents],
            fixed_demand_scale=profile["distribution_demand"]["demand"][
                network.demand_indices[index]
            ],
        )
        np.testing.assert_allclose(
            solved.measurements.feeder_p_kW[index],
            independent.substation_p_kW,
            rtol=2e-6,
        )
        np.testing.assert_allclose(
            solved.measurements.distribution.meter_voltage_pu[agents],
            independent.measurements.meter_voltage_pu,
            rtol=2e-6,
        )
    np.testing.assert_allclose(
        solved.substation_p_kW, solved.measurements.feeder_p_kW.sum()
    )


def test_branch_end_currents_match_independent_newton_solution_and_rating_units():
    pytest.importorskip("pypower")
    from pypower.newtonpf import newtonpf
    from pypower.ppoption import ppoption

    core = TransmissionNetwork.create(
        case_name="case30",
        connection_bus=(7, 21, 30),
        distribution_power_scale=(20.0, 15.0, 10.0),
        line_constraint="current",
    )
    imports = jnp.asarray([500.0, 800.0, 600.0], dtype=jnp.float32)
    case = make_pv_connection_case("case30", (7, 21, 30))
    specified_p = case.p_inj.copy()
    indices = np.asarray(core.connection_bus_index)
    specified_p[indices] += (
        case.bus[indices, 2]
        - np.asarray(imports) * np.asarray(core.distribution_power_scale) / 1000.0
    ) / case.base_mva
    pf = jax.jit(core.solve_pf)(jnp.asarray(specified_p), jnp.asarray(case.q_inj))
    assert float(pf.status.residual) < 1e-5
    solved = pf.measurements
    voltage, converged, _ = newtonpf(
        case.ybus,
        specified_p + 1j * case.q_inj,
        case.v_mag_init * np.exp(1j * case.theta_init),
        case.slack_idx,
        case.pv_idx,
        case.pq_idx,
        ppoption(VERBOSE=0, PF_TOL=1e-10),
    )
    assert converged
    np.testing.assert_allclose(solved.bus_voltage_pu, np.abs(voltage), atol=3e-6)
    ends = np.stack((case.branch_from, case.branch_to), axis=1)
    currents_pu = np.stack(
        (
            case.branch_yff * voltage[case.branch_from]
            + case.branch_yft * voltage[case.branch_to],
            case.branch_ytf * voltage[case.branch_from]
            + case.branch_ytt * voltage[case.branch_to],
        ),
        axis=1,
    )
    base_A = case.base_mva * 1000.0 / (np.sqrt(3.0) * case.bus[ends, 9])
    np.testing.assert_allclose(
        solved.line_current_A, np.abs(currents_pu) * base_A, rtol=2e-4, atol=2e-3
    )
    np.testing.assert_allclose(
        core.line_current_limits_A,
        case.branch[:, 5, None] / case.base_mva * base_A,
        rtol=1e-6,
    )
    assert core.current_limit_source == "case_RATE_A_at_base_kV"
    # Charging/shunts make the branch ends distinct; don't silently keep only
    # the from end or use a single system-wide current limit.
    assert (
        np.max(
            np.abs(
                np.asarray(solved.line_current_A)[:, 0]
                - np.asarray(solved.line_current_A)[:, 1]
            )
        )
        > 1.0
    )
    assert np.unique(np.asarray(core.line_current_limits_A)).size > 1


@pytest.mark.parametrize(
    "feeder_agents",
    [
        (("c",), ("b", "a")),
        (("c", "a"), ("b", "d")),
    ],
)
def test_injected_feeders_use_their_own_voltage_bands(
    verified_profile_data,
    tmp_path,
    feeder_agents,
):
    from unittest.mock import patch

    import matplotlib.pyplot as plt

    from sageflex.viz_tools.dispatch import plot_dispatch
    from sageflex.evaluation.rollouts import RolloutTrace
    from sageflex.viz_tools.rollout_plots import plot_rollout

    agents = [
        {
            "agent_name": name,
            "devices": [
                {
                    "type": "battery",
                    "device_name": "storage",
                    "capacity": 6.0,
                    "max_power": 2.0,
                },
                {"type": "demand", "device_name": "load", "peak_power_kW": 2.0},
            ],
        }
        for name in sorted({name for names in feeder_agents for name in names})
    ]
    # Check both separate traces and a shared vmap with distinct local limits.
    feeders = (
        DistributionFeeder("north", feeder_agents[0], 9, power_scale=1.0),
        DistributionFeeder("south", feeder_agents[1], 10, power_scale=1.0),
    )
    requirements = (
        *build_profile_requirements(agents),
        *TransDistNetEnv.network_profile_requirements(
            SimpleNamespace(
                network_name="ieee13",
                environment_options={"distribution_feeders": feeders},
            )
        ),
    )
    with GrainEpisodeProvider(
        agent_configs=agents,
        profile_requirements=requirements,
        profile_assignments={
            "path": verified_profile_data,
            "assignment": {
                "agents": "shared",
                "devices": {"demand": "shared"},
                "network": {
                    "distribution_demand": "shared",
                    "transmission_demand": "shared",
                },
            },
            "assignment_seed": 42,
        },
        episode_length=4,
        num_parallel_envs=1,
    ) as provider:
        kwargs = dict(
            agent_configs=agents,
            hours=1,
            dt=0.25,
            episode_provider=provider,
            distribution_feeders=feeders,
            environment_parameters=EnvironmentParameters(capacity_scale=1.0),
        )
        standard = TransDistNetEnv(**kwargs)
        episode = jax.tree.map(
            jnp.asarray, provider.get_episode_profiles(0, split="train")
        )
        actions = {
            name: jnp.asarray([0.4], dtype=jnp.float32) for name in standard.agents
        }
        network = standard.network
        # Both sides must survive the global aggregation: an undervoltage in
        # north and an overvoltage in south cannot cancel or replace each other.
        bands = ((1.04, 1.10), (0.95, 1.02))
        changed = network.replace(
            distributions=tuple(
                block.replace(
                    feeder=block.feeder.replace(
                        v_min=lower,
                        v_max=upper,
                        line_amp_limit=current_limit,
                    )
                )
                for block, (lower, upper), current_limit in zip(
                    network.distributions,
                    bands,
                    (250.0, 350.0),
                    strict=True,
                )
            ),
            transmission=network.transmission.replace(
                v_min=0.93, v_max=1.07, line_mva_limit=80.0
            ),
        )
        for env in (standard, TransDistNetEnv(**kwargs, network=changed)):
            state, _ = env.reset(jax.random.key(4), slice_episode_step(episode, 0))
            next_state, timestep, telemetry = env.step_with_telemetry(
                jax.random.key(5),
                state,
                actions,
                slice_episode_step(episode, 1),
            )
            assert not bool(timestep.terminated)
            assert np.all(telemetry["feeder_converged"])
            minima = np.asarray(telemetry["feeder_voltage_min_pu"])
            maxima = np.asarray(telemetry["feeder_voltage_max_pu"])
            lower = (
                np.asarray([block.feeder.v_min for block in env.network.distributions])
                - minima
            )
            upper = maxima - np.asarray(
                [block.feeder.v_max for block in env.network.distributions]
            )
            scales = env.episode_length * np.asarray(
                [
                    (block.feeder.v_max - block.feeder.v_min) / 2.0
                    for block in env.network.distributions
                ]
            )
            raw = max(lower.max(), 0.0) + max(upper.max(), 0.0)
            normalized = max((lower / scales).max(), 0.0) + max(
                (upper / scales).max(), 0.0
            )
            if env is not standard:
                assert lower[0] > 0.0 and upper[1] > 0.0
                assert raw > max(lower.max(), upper.max())
            np.testing.assert_allclose(
                timestep.constraints.raw_global_violations["distribution_voltage_pu"],
                raw,
                rtol=2e-5,
                atol=2e-7,
            )
            np.testing.assert_allclose(
                timestep.constraints.normalised_global_violations[
                    "distribution_voltage"
                ],
                normalized,
                rtol=2e-5,
                atol=2e-6,
            )

            trace = RolloutTrace(
                episode_index=0,
                **jax.tree.map(
                    lambda array: np.asarray(array)[None],
                    dict(
                        actions=actions,
                        states=next_state,
                        time_steps=timestep,
                        telemetry=telemetry,
                    ),
                ),
            )
            with patch("sageflex.viz_tools.dispatch.plt.close", wraps=plt.close) as close:
                plot_dispatch(
                    env,
                    trace,
                    save_path=tmp_path / "limits.png",
                    title="Actual network limits",
                )
            axes = {axis.get_title(): axis for axis in close.call_args.args[0].axes}
            for axis in axes.values():
                if "voltage" in axis.get_title().lower():
                    for line in axis.lines:
                        if len(line.get_xdata()) == 1:
                            # A lone point is invisible without a marker.
                            assert line.get_marker() == "o"
            transmission_limits = {
                line.get_label(): line.get_ydata()[0]
                for line in axes["Transmission voltage (constrained buses)"].lines
                if "limit" in line.get_label()
            }
            assert transmission_limits == {
                "lower limit": env.network.transmission.v_min,
                "upper limit": env.network.transmission.v_max,
            }
            line_limits = [
                line.get_ydata()[0]
                for line in axes["Transmission line flow"].lines
                if line.get_label() == "MVA limit"
            ]
            expected_limits = (
                [env.network.transmission.line_mva_limit] if env is not standard else []
            )
            assert line_limits == expected_limits
            if env is not standard:
                # No single voltage band can describe these two feeders.
                assert "Distribution voltage (all phases)" not in axes
                plotted_limits = [
                    line.get_ydata()[0]
                    for line in axes["Voltage range by feeder"].lines
                    if line.get_linestyle() == "--"
                ]
                np.testing.assert_allclose(
                    sorted(plotted_limits), sorted(np.ravel(bands))
                )
            else:
                assert "Distribution voltage (all phases)" in axes

            if env is not standard:
                with patch("sageflex.viz_tools.rollout_plots.plt.show"):
                    plot_rollout(env, trace, save_path=tmp_path / "grouped-limits.png")
                figure = plt.gcf()
                try:
                    axes = {axis.get_title(): axis for axis in figure.axes}
                    for name, block in zip(
                        env.network.feeder_names,
                        env.network.distributions,
                        strict=True,
                    ):
                        axis = axes[f"{name} voltage (all phases)"]
                        limits = {
                            line.get_label(): line.get_ydata()[0]
                            for line in axis.lines
                            if "limit" in line.get_label()
                        }
                        assert limits == {
                            "lower limit": block.feeder.v_min,
                            "upper limit": block.feeder.v_max,
                        }
                finally:
                    plt.close(figure)


def test_resolved_agent_config_preserves_feeder_local_placements(verified_profile_data):
    agents = [
        {
            "agent_name": name,
            "devices": [
                {
                    "type": "battery",
                    "device_name": "storage",
                    "capacity": 6.0,
                    "max_power": 2.0,
                },
            ],
        }
        for name in ("a", "b")
    ]
    # Global agent order differs from feeder order; the second feeder has a
    # nonzero offset in runtime voltage arrays but uses local config indices.
    feeders = (
        DistributionFeeder("north", ("b",), 9, power_scale=1.0),
        DistributionFeeder("south", ("a",), 10, power_scale=1.0),
    )
    requirements = (
        *build_profile_requirements(agents),
        *TransDistNetEnv.network_profile_requirements(
            SimpleNamespace(
                network_name="ieee13",
                environment_options={"distribution_feeders": feeders},
            )
        ),
    )
    with GrainEpisodeProvider(
        agent_configs=agents,
        profile_requirements=requirements,
        profile_assignments={
            "path": verified_profile_data,
            "assignment": {
                "agents": "shared",
                "devices": {},
                "network": {
                    "distribution_demand": "shared",
                    "transmission_demand": "shared",
                },
            },
            "assignment_seed": 42,
        },
        episode_length=4,
        num_parallel_envs=1,
    ) as provider:
        kwargs = dict(
            hours=1,
            dt=0.25,
            episode_provider=provider,
            distribution_feeders=feeders,
            environment_parameters=EnvironmentParameters(capacity_scale=1.0),
        )
        original = TransDistNetEnv(agent_configs=agents, **kwargs)
        rebuilt = TransDistNetEnv(
            agent_configs=original.agent_configs,
            network_seed=97,
            **kwargs,
        )
        for before, after in zip(
            original.network.distributions,
            rebuilt.network.distributions,
            strict=True,
        ):
            np.testing.assert_array_equal(before.meter_to_bus, after.meter_to_bus)
        np.testing.assert_array_equal(
            original.device_net_indices, rebuilt.device_net_indices
        )
