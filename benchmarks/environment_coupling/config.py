"""Three matched battery sites under progressively wider network coupling."""

from sageflex.algorithms.gradmap import GRADMAP
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.envs.trans_distnet_env import EnvironmentParameters as CoupledParameters
from sageflex.networks.feeder_config import DistributionFeeder


def experiment(environment, constrained=True):
    """Keep assets and data fixed; controls omit only the target grid penalty."""
    agents = [dict(agent_name=name, devices=[
        dict(type="battery", device_name="battery", capacity=1200., max_power=300.,
             end_soc_target=600., net_index=phase),
        dict(type="demand", device_name="demand", peak_power_kW=160., net_index=phase),
        dict(type="solar", device_name="solar", peak_power_kW=600., net_index=phase),
    ]) for name, phase in zip(("A", "B", "C"), (33, 34, 35))]
    penalties = dict(soc_step=1000., soc_end=1000.)
    assignment = dict(agents="shared", devices=dict(demand="shared", solar="shared"), network={})
    common_grid = dict(capacity_scale=1., v_min=.95, v_max=1.05,
                       feeder_base_load_scale=.2, distribution_power_flow="implicit_zbus",
                       distribution_linear_solver="native_lu", distribution_derivative="implicit")
    if environment == "hems":
        env_class, network = HEMS, "hems"
        options = dict(environment_parameters=HEMSParameters(
            capacity_scale=1., substation_import_limit=800., substation_export_limit=600.))
        penalties["substation"] = 5000. if constrained else 0.
    elif environment == "distribution":
        env_class, network = DistNetEnv, "ieee13"
        # Same phase, distinct paths: 632 is upstream of 675; 680 is a lateral.
        for agent, connection in zip(agents, (0, 33, 18)):
            for device in agent["devices"]:
                device["net_index"] = connection
        options = dict(environment_parameters=DistributionParameters(**common_grid))
        assignment["network"] = dict(distribution_demand="shared")
        penalties["voltage"] = 5000. if constrained else 0.
    else:
        env_class, network = TransDistNetEnv, "ieee13"
        options = dict(
            transmission_case="case30",
            distribution_feeders=tuple(DistributionFeeder(
                name=f"feeder_{name}", agents=(name,), transmission_bus=bus,
                power_scale=50.,
            ) for name, bus in zip(("A", "B", "C"), (7, 21, 30))),
            environment_parameters=CoupledParameters(
                **{**common_grid, "v_max": 1.08}, transmission_linear_solver="native_lu",
                transmission_line_constraint="current",
                # Training-only AC screening: B discharging and C charging both
                # relieve branch 21--22 (row 28); all other ratings remain loose.
                transmission_line_current_limits_A=tuple(
                    98. if branch == 28 else 500. for branch in range(41)),
            ),
        )
        assignment["network"] = dict(distribution_demand="shared", transmission_demand="shared")
        penalties.update(distribution_voltage=5000., transmission_voltage=5000.,
                         transmission_current=60000. if constrained else 0.)
    return dict(
        data_path="coupling_illustration", algorithm=GRADMAP, environment=env_class, network_name=network,
        seed=42, training_episode_order_seed=42, evaluation_seed=1001,
        action_type="continuous", hours=24, dt=1.,
        num_parallel_envs=500, episode_batch_size=500, steps_per_environment_per_update=24,
        training_updates=300, hidden_dims=(32, 32), activation="tanh",
        learning_rate=.002, initial_log_std=-2., entropy_coefficient=.001,
        proximal_updates=20, initial_proximal_coefficient=1000., record_episode_batches=True,
        updates_per_chunk=1, checkpoint_interval_chunks=150, max_resume_checkpoints=2,
        validation_interval_chunks=50, selection_strategy="validation", validation_seeds=(101,),
        validation_fraction=.25, test_fraction=.25, evaluation_batch_size=3,
        tracking_mode="disabled", runs_directory="benchmarks/environment_coupling/records",
        run_name=f"{environment}_{'limited' if constrained else 'ignored'}",
        profile_assignments=dict(assignment=assignment, assignment_seed=42),
        agent_configs=agents, environment_options=options, constraint_penalties=penalties,
    )
