import numpy as np
import jax.numpy as jnp

from sageflex.algorithms.primal_dual_marl import (
    MARLTrainer,
    TrainingConfig,
    get_active_constraint_weights,
)


def _agent_configs():
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {
                    "type": "battery",
                    "capacity": 8.0,
                    "max_power": 3.0,
                    "end_soc_target": 4.0,
                },
                {
                    "type": "heat_pump",
                    "p_rated": 3.5,
                    "p_rated_ref": 3.5,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                },
            ],
        }
    ]


def test_get_active_constraint_weights_uses_fixed_coeffs_for_fixed_mode():
    config = TrainingConfig(
        constraint_mode="fixed",
        constraint_coeffs={"soc_step": 3.0, "substation": 7.0},
        constraint_lrs={"soc_step": 99.0},
    )
    assert get_active_constraint_weights(config) == {"soc_step": 3.0, "substation": 7.0}


def test_fixed_constraint_mode_keeps_penalties_constant():
    config = TrainingConfig(
        algorithm="primal_dual_marl",
        policy_variant="ippo",
        constraint_mode="fixed",
        network_name="hems",
        batch_size=1,
        num_dual_iterations=1,
        primal_steps_per_dual=1,
        ppo_epochs=1,
        data_size=5,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        constraint_coeffs={
            "soc_step": 1.5,
            "soc_end": 2.5,
            "temp_step": 3.5,
            "temp_end": 4.5,
            "gen_ramp": 0.0,
            "substation": 5.5,
        },
    )
    trainer = MARLTrainer(config)

    expected = np.array([1.5, 2.5, 3.5, 4.5, 0.0, 5.5], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(trainer.dual_state["lambdas"]), expected)

    updated = trainer._dual_update_step(
        trainer.dual_state,
        jnp.ones(trainer.n_constraints, dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        np.asarray(updated["lambdas"]),
        expected,
    )


def test_dual_constraint_mode_updates_lambdas():
    config = TrainingConfig(
        algorithm="primal_dual_marl",
        policy_variant="ippo",
        constraint_mode="dual",
        network_name="hems",
        batch_size=1,
        num_dual_iterations=1,
        primal_steps_per_dual=1,
        ppo_epochs=1,
        data_size=5,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        constraint_lrs={
            "soc_step": 2.0,
            "soc_end": 0.0,
            "temp_step": 0.0,
            "temp_end": 0.0,
            "gen_ramp": 0.0,
            "substation": 4.0,
        },
    )
    trainer = MARLTrainer(config)

    updated = trainer._dual_update_step(
        trainer.dual_state,
        jnp.array([1.0, 10.0, 10.0, 10.0, 10.0, 0.5], dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        np.asarray(updated["lambdas"]),
        np.array([2.0, 0.0, 0.0, 0.0, 0.0, 2.0], dtype=np.float32),
    )
