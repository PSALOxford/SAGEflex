"""Paper-scale 10-agent IEEE-13 Primal-Dual GradMAP experiment.

The sibling GradMA and primal-dual IPPO configs import the same environment
definition from this file so that only the learning algorithm changes.
"""

from sageflex.algorithms.gradmap import PRDL_GRADMAP
from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters


_CAPACITY_SCALE = 80.0
_BATTERY_CAPACITIES_KWH = (
    11.643736,
    9.633271,
    12.151588,
    11.184208,
)
_HEAT_PUMP_RATINGS_KW = (4.236436, 7.198091, 6.477429)
_GENERATOR_MAX_POWER_KW = (5.858193, 3.884341, 4.851158)


def _passive_devices(maximum_power_kW: float, resource_index: int) -> list[dict]:
    """Match each controllable device with local demand and rooftop solar."""
    solar_scale = 0.5 if resource_index % 2 == 0 else 1.5
    return [
        dict(
            type="demand",
            device_name="demand_main",
            peak_power_kW=maximum_power_kW * _CAPACITY_SCALE,
        ),
        dict(
            type="solar",
            device_name="solar_main",
            peak_power_kW=maximum_power_kW * solar_scale * _CAPACITY_SCALE,
        ),
    ]


def _comparison_agents() -> list[dict]:
    """Return the paper's 4-battery, 3-heat-pump, 3-generator mix."""
    agents: list[dict] = []
    for battery_index, capacity_kWh in enumerate(_BATTERY_CAPACITIES_KWH):
        maximum_power_kW = 0.5 * capacity_kWh
        agents.append(
            dict(
                agent_name=f"battery_agent_{battery_index}",
                devices=[
                    dict(
                        type="battery",
                        device_name="battery_main",
                        capacity=capacity_kWh,
                        max_power=maximum_power_kW,
                        end_soc_target=0.5 * capacity_kWh,
                        use_nonlinear_efficiency=False,
                        device_safe_clipping=True,
                    ),
                    *_passive_devices(maximum_power_kW, battery_index),
                ],
            )
        )

    for heat_pump_index, rated_power_kW in enumerate(_HEAT_PUMP_RATINGS_KW):
        agents.append(
            dict(
                agent_name=f"heat_pump_agent_{heat_pump_index}",
                devices=[
                    dict(
                        type="heat_pump",
                        device_name="heat_pump_main",
                        p_rated=rated_power_kW,
                        p_rated_ref=5.6,
                        c_th=2.0,
                        r_th=5.0,
                        cop=2.25,
                        theta_r=20.0,
                        end_temp_target=20.0,
                        deadband=1.0,
                        device_safe_clipping=True,
                    ),
                    *_passive_devices(rated_power_kW, heat_pump_index),
                ],
            )
        )

    for generator_index, maximum_power_kW in enumerate(
        _GENERATOR_MAX_POWER_KW
    ):
        agents.append(
            dict(
                agent_name=f"generator_agent_{generator_index}",
                devices=[
                    dict(
                        type="gen",
                        device_name="generator_main",
                        p_max=maximum_power_kW,
                        p_min=0.2 * maximum_power_kW,
                        ramp_up=0.5,
                        ramp_down=0.5,
                        device_safe_clipping=True,
                    ),
                    *_passive_devices(maximum_power_kW, generator_index),
                ],
            )
        )
    return agents


def _comparison_config() -> dict:
    """Scientific settings shared exactly by GradMAP, GradMA, and IPPO."""
    return dict(
        # Required subpath below repository data/. Initialise and verify it
        # before training; see docs/training.md.
        data_path="distnet",
        environment=DistNetEnv,
        network_name="ieee13",
        action_type="continuous",
        seed=42,
        training_episode_order_seed=42,
        evaluation_seed=12345,
        selection_strategy="validation",
        validation_seeds=(101, 202, 303),
        hours=24,
        dt=0.25,
        profile_assignments={
            "assignment": {
                "agents": "sample_with_replacement",
                "devices": {
                    "demand": "sample_with_replacement",
                    "solar": "sample_with_replacement",
                    "heat_pump": "sample_with_replacement",
                },
                "network": {"distribution_demand": "shared"},
            },
            "assignment_seed": 42,
        },
        num_parallel_envs=500,
        steps_per_environment_per_update=96,
        updates_per_chunk=10,
        checkpoint_interval_chunks=1,
        validation_interval_chunks=5,
        validation_fraction=31 / 396,
        test_fraction=31 / 396,
        feasibility_tolerance=1e-3,
        max_gradient_norm=0.5,
        environment_options={
            "environment_parameters": EnvironmentParameters(
                v_min=0.95,
                v_max=1.05,
                feeder_base_load_scale=0.2,
                capacity_scale=_CAPACITY_SCALE,
                # Power-flow representation:
                # - "explicit_zbus": retain dense Z; measured faster on IEEE13.
                # - "implicit_zbus": retain sparse Y and solve at each iteration.
                distribution_power_flow="explicit_zbus",
                # Linear solver:
                # - "native_gmres" and "native_bicgstab" work on CPU and GPU.
                # - "spineax_cudss" requires implicit_zbus, CUDA 13, and the
                #   cuda13-spineax extra; benchmark it at the intended batch size.
                distribution_linear_solver="native_bicgstab",
                # Gradient path: "implicit" differentiates the converged root
                # and is required by implicit_zbus. "unrolled" differentiates
                # the fixed trace of up to 20 explicit_zbus iterations.
                distribution_derivative="implicit",
            ),
        },
        agent_configs=_comparison_agents(),
        tracking_mode="disabled",
    )


config = {
    **_comparison_config(),
    "algorithm": PRDL_GRADMAP,
    "learning_rate": 5e-4,
    "entropy_coefficient": 0.01,
    "initial_log_std": -2.0,
    "dual_updates": 20,
    "policy_updates_per_dual_update": 10,
    "dual_learning_rates": {
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "voltage": 150.0,
    },
    "proximal_updates": 80,
    # None uses num_parallel_envs; otherwise use an integer multiple of it.
    # E.g. num_parallel_envs=5 and episode_batch_size=10 accumulate two groups
    # before each proximal optimizer step, without changing the effective batch.
    "episode_batch_size": None,
    # True trades extra physical replay work for lower gradient memory.
    "checkpoint_environment_step": False,
    "initial_proximal_coefficient": 50.0,
    "minimum_proximal_coefficient": 50.0,
    "maximum_proximal_coefficient": 1e4,
    "proximal_adjustment_factor": 1.1,
    "trust_region_radius": 0.03,
    "hidden_dims": (16,),
    "activation": "tanh",
    "run_name": "prdl_gradmap_ieee13_10_agents",
}
