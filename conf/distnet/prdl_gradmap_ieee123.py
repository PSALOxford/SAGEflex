"""Standalone-comparable IEEE-123 Primal-Dual GradMAP experiment."""

from sageflex.algorithms.gradmap import PRDL_GRADMAP_DEFINITION
import numpy as np

from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters


_NUM_AGENTS = 1000
_CAPACITY_SCALE = 1.5
_SOLAR_FLUCTUATION_ENVELOPE = 1.3


def _passive_devices(
    maximum_power_kW: float,
    resource_index: int,
) -> list[dict]:
    """Match the standalone demand and fluctuating rooftop-solar scaling."""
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
            peak_power_kW=(
                maximum_power_kW
                * solar_scale
                * _CAPACITY_SCALE
                * _SOLAR_FLUCTUATION_ENVELOPE
            ),
        ),
    ]


def _standalone_agents() -> list[dict]:
    """Recreate the standalone seed-42 334/333/333 device population."""
    random_generator = np.random.default_rng(seed=42)
    agents: list[dict] = []

    for battery_index in range(334):
        capacity_kWh = 10.0 * random_generator.uniform(0.7, 1.3)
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

    for heat_pump_index in range(333):
        rated_power_kW = 5.6 * random_generator.uniform(0.7, 1.3)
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

    for generator_index in range(333):
        maximum_power_kW = 5.0 * random_generator.uniform(0.7, 1.3)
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

    assert len(agents) == _NUM_AGENTS
    return agents


def _standalone_comparison_config() -> dict:
    """Return the common environment, data, and runner protocol."""
    return dict(
        data_path="gradma_ieee123",
        environment=DistNetEnv,
        network_name="ieee123",
        action_type="continuous",
        seed=42,
        training_episode_order_seed=42,
        # The standalone evaluator folds 12345 into the training seed.
        evaluation_seed=42 + 12345,
        selection_strategy="final",
        validation_seeds=(),
        hours=24,
        dt=0.25,
        profile_assignments={
            "assignment": {
                "agents": "shared",
                "devices": {
                    "demand": "unique",
                    "solar": "unique",
                    "heat_pump": "shared",
                },
                "network": {"distribution_demand": "shared"},
            },
            "assignment_seed": 42,
        },
        num_parallel_envs=500,
        steps_per_environment_per_update=96,
        updates_per_chunk=10,
        checkpoint_interval_chunks=20,
        validation_interval_chunks=20,
        validation_fraction=0.0,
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
                distribution_power_flow="implicit_zbus",
                # Linear solver:
                # - "native_gmres" and "native_bicgstab" work on CPU and GPU.
                # - "spineax_cudss" requires implicit_zbus, CUDA 13, and the
                #   cuda13-spineax extra; benchmark it at the intended batch size.
                distribution_linear_solver="spineax_cudss",
                # Gradient path: "implicit" differentiates the converged root
                # and is required by implicit_zbus. "unrolled" differentiates
                # the fixed trace of up to 20 explicit_zbus iterations.
                distribution_derivative="implicit",
            ),
        },
        agent_configs=_standalone_agents(),
        tracking_mode="disabled",
    )


config = {
    **_standalone_comparison_config(),
    "algorithm": PRDL_GRADMAP_DEFINITION,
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
    "initial_proximal_coefficient": 50.0,
    "minimum_proximal_coefficient": 50.0,
    "maximum_proximal_coefficient": 1e4,
    "proximal_adjustment_factor": 1.1,
    "trust_region_radius": 0.03,
    "hidden_dim": 16,
    "activation": "tanh",
    "run_name": "prdl_gradmap_ieee123_1000_agents",
}
