"""Tests for individual device and power-flow environment blocks."""

import jax
import jax.numpy as jnp
from flax.core import freeze
import numpy as np
import pytest

from sageflex.envs.env_blocks import (
    BlockBattery,
    BlockGen,
    BlockHeatPump,
    BlockNonControllableDemand,
    BlockNonControllableSolar,
    _combine_two_sided_margin,
    interpretable_efficiency_curve,
)
from sageflex.envs.types import EnvState


def make_state(
    num_devices: int = 1,
    t: int = 0,
    episode_length: int = 24,
    soc=None,
    indoor_temp=None,
    gen_p=None,
    demand=None,
    solar=None,
    p_imp=None,
    p_exp=None,
    outdoor_temp=None,
) -> EnvState:
    """Build a minimal HEMS State for block-level tests."""
    del episode_length
    soc = (
        jnp.zeros(num_devices, dtype=jnp.float32)
        if soc is None
        else jnp.asarray(soc, dtype=jnp.float32)
    )
    indoor_temp = (
        jnp.ones(num_devices, dtype=jnp.float32) * 20.0
        if indoor_temp is None
        else jnp.asarray(indoor_temp, dtype=jnp.float32)
    )
    gen_p = (
        jnp.zeros(num_devices, dtype=jnp.float32)
        if gen_p is None
        else jnp.asarray(gen_p, dtype=jnp.float32)
    )
    demand = (
        jnp.ones(num_devices, dtype=jnp.float32)
        if demand is None
        else jnp.asarray(demand, dtype=jnp.float32)
    )
    solar = (
        jnp.zeros(num_devices, dtype=jnp.float32)
        if solar is None
        else jnp.asarray(solar, dtype=jnp.float32)
    )
    p_imp = (
        jnp.ones(num_devices, dtype=jnp.float32) * 0.3
        if p_imp is None
        else jnp.asarray(p_imp, dtype=jnp.float32)
    )
    p_exp = (
        jnp.ones(num_devices, dtype=jnp.float32) * 0.1
        if p_exp is None
        else jnp.asarray(p_exp, dtype=jnp.float32)
    )
    outdoor_temp = (
        jnp.ones(num_devices, dtype=jnp.float32) * 5.0
        if outdoor_temp is None
        else jnp.asarray(outdoor_temp, dtype=jnp.float32)
    )
    return EnvState(
        t=jnp.asarray(t, dtype=jnp.int32),
        soc=soc,
        indoor_temp=indoor_temp,
        previous_generator_power=gen_p,
        profile_values=freeze(
            {
                "agent": {
                    "import_price": p_imp,
                    "export_price": p_exp,
                },
                "demand": {"demand": demand},
                "solar": {"solar": solar},
                "heat_pump": {"outdoor_temp": outdoor_temp},
            }
        ),
        user_state=(),
    )


EMPTY_PROFILE_VALUES = freeze({})


def _assert_tree_finite(tree) -> None:
    """Require every numeric leaf produced by a block to remain finite."""
    assert all(
        np.isfinite(np.asarray(leaf)).all()
        for leaf in jax.tree.leaves(tree)
    )


def _heat_pump_profile(state: EnvState, index: int = 0):
    """Select one scalar profile mapping as the coordinator's vmap would."""
    return freeze(
        {
            "outdoor_temp": state.profile_values["heat_pump"]["outdoor_temp"][
                index
            ]
        }
    )


def make_battery(
    capacity=10.0,
    max_power=5.0,
    end_soc_target=5.0,
    dt=1.0,
    charge_eff=0.95,
    discharge_eff=0.95,
) -> BlockBattery:
    return BlockBattery.from_config(
        {
            "capacity": capacity,
            "max_power": max_power,
            "end_soc_target": end_soc_target,
            "charge_eff": charge_eff,
            "discharge_eff": discharge_eff,
        },
        dt=dt,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )


def make_heat_pump(
    theta_r=20.0, p_rated=5.6, cop=2.5, deadband=1.0, dt=1.0
) -> BlockHeatPump:
    return BlockHeatPump.from_config(
        {
            "theta_r": theta_r,
            "p_rated": p_rated,
            "cop": cop,
            "deadband": deadband,
        },
        dt=dt,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )


def make_gen(p_min=0.0, p_max=10.0, ramp_up=0.1, ramp_down=0.1, dt=1.0) -> BlockGen:
    return BlockGen.from_config(
        {
            "p_min": p_min,
            "p_max": p_max,
            "ramp_up": ramp_up,
            "ramp_down": ramp_down,
        },
        dt=dt,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )


def test_efficiency_curve_boundary_values():
    """Efficiency at full load should equal eta_1; at zero load should equal eta_0."""
    eta_1, eta_0, k = 90.0, 30.0, 5.0

    eff_full = interpretable_efficiency_curve(jnp.array(1.0), eta_1, eta_0, k)
    eff_zero = interpretable_efficiency_curve(jnp.array(0.0), eta_1, eta_0, k)

    np.testing.assert_allclose(float(eff_full), eta_1 / 100.0, atol=1e-5)
    np.testing.assert_allclose(float(eff_zero), eta_0 / 100.0, atol=1e-5)


def test_nonlinear_efficiency_avoids_endpoint_cancellation() -> None:
    battery = BlockBattery.from_config(
        {
            "capacity": 1.0,
            "max_power": 1.0e-12,
            "end_soc_target": 0.5,
            "use_nonlinear_efficiency": True,
            "eta_0_dis": 7.457653,
            "eta_1_dis": 2.9992456e-10,
            "k_dis": 2.3435726e-37,
            "eta_0_chg": 30.0,
            "eta_1_chg": 90.0,
            "k_chg": 5.0,
            "deg_cost_coeff": 0.0,
            "device_safe_clipping": True,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = jax.jit(battery.step)(
        make_state(soc=[0.5]),
        jnp.asarray([-1.0], dtype=jnp.float32),
        0,
        EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(result)
    assert float(
        interpretable_efficiency_curve(
            jnp.asarray(1.0, dtype=jnp.float32),
            battery.eta_1_dis,
            battery.eta_0_dis,
            battery.k_dis,
        )
    ) > 0.0


def test_efficiency_curve_symmetric_about_zero():
    """Efficiency curve is symmetric: x and -x should give the same efficiency."""
    x = jnp.array(0.6)
    eff_pos = interpretable_efficiency_curve(x, 90.0, 30.0, 5.0)
    eff_neg = interpretable_efficiency_curve(-x, 90.0, 30.0, 5.0)
    np.testing.assert_allclose(float(eff_pos), float(eff_neg), atol=1e-6)


def test_efficiency_curve_is_stable_for_tiny_positive_shape_parameter():
    values = interpretable_efficiency_curve(
        jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float32),
        eta_1=90.0,
        eta_0=30.0,
        k=1.0e-20,
    )

    assert bool(jnp.all(jnp.isfinite(values)))
    np.testing.assert_allclose(values, [0.3, 0.6, 0.9], rtol=1e-5)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("charge_eff", 1.0e-38),
        ("discharge_eff", 1.0e-38),
        ("eta_0_chg", 1.0e-37),
        ("eta_1_chg", 1.0e-37),
        ("eta_0_dis", 1.0e-37),
        ("eta_1_dis", 1.0e-37),
    ),
)
def test_battery_rejects_numerically_unstable_efficiencies(
    field: str,
    value: float,
) -> None:
    config = {field: value}
    if field.startswith("eta_"):
        config["use_nonlinear_efficiency"] = True
    with pytest.raises(ValueError, match="normal .*float32"):
        BlockBattery.from_config(
            config,
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


@pytest.mark.parametrize(
    "config",
    (
        {
            "use_nonlinear_efficiency": False,
            "eta_0_chg": 1.0e-37,
            "eta_1_chg": 1.0e-37,
            "eta_0_dis": 1.0e-37,
            "eta_1_dis": 1.0e-37,
        },
        {
            "use_nonlinear_efficiency": True,
            "charge_eff": 2.0e-38,
            "discharge_eff": 2.0e-38,
        },
    ),
)
def test_battery_validates_only_the_active_efficiency_model(
    config: dict[str, object],
) -> None:
    battery = BlockBattery.from_config(
        config,
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = battery.step(
        make_state(soc=[5.0]),
        jnp.asarray([-1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(battery)
    _assert_tree_finite(result)


def test_battery_rejects_one_step_state_overflow() -> None:
    with pytest.raises(ValueError, match="maximum reachable SoC"):
        BlockBattery.from_config(
            {
                "capacity": 3.0e38,
                "max_power": 1.0e38,
                "charge_eff": 1.0,
                "discharge_eff": 1.0,
            },
            dt=1.0,
            episode_length=1,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_unclipped_battery_rejects_horizon_state_overflow() -> None:
    with pytest.raises(ValueError, match="reachable SoC"):
        BlockBattery.from_config(
            {
                "capacity": 1.0,
                "max_power": 2.0e37,
                "charge_eff": 1.0,
                "discharge_eff": 1.0,
                "device_safe_clipping": False,
            },
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_battery_rejects_unstable_terminal_normalisation() -> None:
    with pytest.raises(ValueError, match="normalised terminal margin"):
        BlockBattery.from_config(
            {
                "capacity": 3.0e38,
                "max_power": 1.0,
                "end_soc_target": np.finfo(np.float32).tiny,
            },
            dt=1.0,
            episode_length=1,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


@pytest.mark.parametrize("device_safe_clipping", (True, False))
def test_battery_accepted_numeric_boundary_has_finite_outputs(
    device_safe_clipping: bool,
) -> None:
    battery = BlockBattery.from_config(
        {
            "capacity": 2.0e30,
            "max_power": 1.0e30,
            "end_soc_target": 1.0e30,
            "deg_cost_coeff": 1.0e-30,
            "device_safe_clipping": device_safe_clipping,
        },
        dt=0.25,
        episode_length=2,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = battery.step(
        make_state(t=1, soc=[1.0e30]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(result)


def test_clipped_battery_power_avoids_large_soc_cancellation() -> None:
    battery = BlockBattery.from_config(
        {
            "capacity": 1.0e8,
            "max_power": 5.0,
            "end_soc_target": 99_999_992.0,
            "charge_eff": 1.0,
            "discharge_eff": 1.0,
            "deg_cost_coeff": 6.0e37,
            "device_safe_clipping": True,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = battery.step(
        make_state(soc=[99_999_992.0]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(result)
    np.testing.assert_allclose(result.actual_power, 5.0)
    np.testing.assert_allclose(result.raw_cost, 3.0e38, rtol=1e-6)


def test_unclipped_battery_power_avoids_state_difference_cancellation() -> None:
    battery = BlockBattery.from_config(
        {
            "capacity": 1.0e30,
            "max_power": 1.0,
            "end_soc_target": 5.0e29,
            "charge_eff": 1.0,
            "discharge_eff": 1.0,
            "device_safe_clipping": False,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = battery.step(
        make_state(soc=[5.0e29]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(result)
    np.testing.assert_allclose(result.actual_power, 1.0)


def test_clipped_battery_recovered_power_never_exceeds_command() -> None:
    max_power = float(np.float32(1_660_807_600.0))
    battery = BlockBattery.from_config(
        {
            "capacity": 1.0e20,
            "max_power": max_power,
            "end_soc_target": 0.0,
            "charge_eff": float(np.float32(4.362437e-13)),
            "discharge_eff": 1.0,
            "deg_cost_coeff": float(np.float32(1.0e16)),
            "device_safe_clipping": True,
        },
        dt=float(np.float32(13_944_580_000_000.0)),
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = battery.step(
        make_state(soc=[0.0]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(result)
    assert float(result.actual_power) <= max_power


@pytest.mark.parametrize("nonlinear", (False, True))
def test_battery_full_charge_and_discharge_remain_finite(
    nonlinear: bool,
) -> None:
    config = {
        "charge_eff": 1.0e-4,
        "discharge_eff": 1.0e-4,
        "use_nonlinear_efficiency": nonlinear,
        "eta_0_chg": 10.0,
        "eta_1_chg": 10.0,
        "eta_0_dis": 10.0,
        "eta_1_dis": 10.0,
        "k_chg": 1.0e-20,
        "k_dis": 1.0e-20,
    }
    battery = BlockBattery.from_config(
        config,
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    state = make_state(soc=[5.0])

    for action in (-1.0, 1.0):
        result = battery.step(
            state,
            jnp.asarray([action], dtype=jnp.float32),
            device_index=0,
            profile_values=EMPTY_PROFILE_VALUES,
        )
        assert all(
            np.isfinite(np.asarray(leaf)).all()
            for leaf in jax.tree.leaves(result)
        )


# ---------------------------------------------------------------------------
# Passive profile blocks
# ---------------------------------------------------------------------------


def test_passive_demand_is_positive_and_solar_is_negative():
    """Passive profiles follow the net-load sign convention."""
    state = make_state(
        num_devices=4,
        demand=[0.0, 2.5, 0.0, 4.0],
        solar=[0.0, 0.0, 1.5, 3.0],
    )

    device_indices = jnp.arange(4, dtype=jnp.int32)
    demand = BlockNonControllableDemand.step_batch(
        (), state, device_indices, state.profile_values["demand"]
    )
    solar = BlockNonControllableSolar.step_batch(
        (), state, device_indices, state.profile_values["solar"]
    )

    np.testing.assert_array_equal(
        np.asarray(demand),
        np.asarray([0.0, 2.5, 0.0, 4.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(solar),
        np.asarray([0.0, 0.0, -1.5, -3.0], dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# BlockBattery
# ---------------------------------------------------------------------------


def test_battery_charging_increases_soc():
    """Full positive action should increase SoC by approximately max_power * eff * dt."""
    capacity, max_power, dt = 10.0, 5.0, 1.0
    bat = make_battery(capacity=capacity, max_power=max_power, dt=dt, charge_eff=0.95)
    init_soc = 2.0
    state = make_state(soc=[init_soc])
    action = jnp.array([1.0])  # full charge

    result = bat.step(state, action, device_index=0, profile_values=EMPTY_PROFILE_VALUES)

    expected_soc = init_soc + max_power * 0.95 * dt
    np.testing.assert_allclose(float(result.next_phys_state), expected_soc, atol=1e-4)
    assert float(result.net_load_contrib) > 0.0  # battery charging draws from grid


def test_battery_discharging_decreases_soc():
    """Full negative action should decrease SoC and contribute negative net load."""
    bat = make_battery(capacity=10.0, max_power=5.0, dt=1.0, discharge_eff=0.95)
    init_soc = 8.0
    state = make_state(soc=[init_soc])
    action = jnp.array([-1.0])  # full discharge

    result = bat.step(state, action, device_index=0, profile_values=EMPTY_PROFILE_VALUES)

    assert float(result.next_phys_state) < init_soc
    assert float(result.net_load_contrib) < 0.0


def test_battery_soc_clamped_within_bounds():
    """Device-safe clipping keeps SoC inside the physical capacity."""
    bat = make_battery(capacity=10.0, max_power=5.0, dt=1.0)

    # Try to overcharge from near-full
    state_full = make_state(soc=[9.9])
    result_over = bat.step(
        state_full,
        jnp.array([1.0]),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    assert float(result_over.next_phys_state) <= 10.0 + 1e-5

    # Try to over-discharge from near-empty
    state_empty = make_state(soc=[0.1])
    result_under = bat.step(
        state_empty,
        jnp.array([-1.0]),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    assert float(result_under.next_phys_state) >= -1e-5


def test_battery_terminal_constraint_fires_only_on_done():
    """Terminal SoC violation should appear only on the final transition."""
    bat = make_battery(capacity=10.0, max_power=5.0, end_soc_target=5.0, dt=1.0)
    # SoC below target, zero action
    action = jnp.array([0.0])

    state_mid = make_state(soc=[2.0], t=10, episode_length=24)
    state_done = make_state(soc=[2.0], t=23, episode_length=24)  # last step

    result_mid = bat.step(
        state_mid,
        action,
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    result_done = bat.step(
        state_done,
        action,
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert float(jax.nn.relu(result_done.raw_end_soc_margin)) > 0.0
    assert float(jax.nn.relu(result_mid.raw_end_soc_margin)) == 0.0
    np.testing.assert_allclose(
        jax.nn.relu(result_done.raw_end_soc_margin),
        3.0,
    )
    np.testing.assert_allclose(
        jax.nn.relu(result_done.normalised_end_soc_margin),
        3.0 / bat.end_soc_target,
    )


def test_device_horizon_remains_an_exact_static_integer() -> None:
    horizon = 16_777_217
    battery = BlockBattery.from_config(
        {},
        dt=1.0,
        episode_length=horizon,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    heat_pump = BlockHeatPump.from_config(
        {},
        dt=1.0,
        episode_length=horizon,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    generator = BlockGen.from_config(
        {},
        dt=1.0,
        episode_length=horizon,
        capacity_scale=1.0,
        default_action_type="continuous",
    )

    assert tuple(
        block.episode_length for block in (battery, heat_pump, generator)
    ) == (horizon, horizon, horizon)

    before_terminal = battery.step(
        make_state(t=horizon - 2, soc=[0.0]),
        jnp.asarray([0.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    terminal = battery.step(
        make_state(t=horizon - 1, soc=[0.0]),
        jnp.asarray([0.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    assert float(before_terminal.raw_end_soc_margin) == 0.0
    assert float(terminal.raw_end_soc_margin) > 0.0


def test_battery_discharge_produces_negative_net_load_contrib():
    """
    Battery discharging should produce a negative net_load_contrib (export to grid).
    Device cost is separate from the environment's authoritative reward.
    """
    bat = make_battery(capacity=10.0, max_power=5.0, dt=1.0)
    state = make_state(soc=[8.0], p_exp=[0.5], demand=[0.0], solar=[0.0])

    result_idle = bat.step(
        state,
        jnp.array([0.0]),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    result_discharge = bat.step(
        state,
        jnp.array([-1.0]),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    # Discharging incurs degradation cost; idle does not.
    assert float(result_discharge.raw_cost) > float(result_idle.raw_cost)
    # Discharging reduces net load (export to grid → negative contribution)
    assert float(result_discharge.net_load_contrib) < float(result_idle.net_load_contrib)


def test_battery_contribution_excludes_household_baseline():
    """Battery net load contains only battery power."""
    bat = make_battery()
    state = make_state(demand=[8.0], solar=[3.0])

    result = bat.step(
        state,
        jnp.asarray([0.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert float(result.net_load_contrib) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# BlockHeatPump
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "legacy_key",
    (
        "comfort_penalty_coeff",
        "comfort_end_penalty_coeff",
        "temp_t_penalty_coeff",
        "temp_end_penalty_coeff",
    ),
)
def test_heatpump_from_config_rejects_obsolete_penalty_keys(legacy_key):
    with pytest.raises(ValueError, match="unknown keys"):
        BlockHeatPump.from_config(
            {legacy_key: 2.0},
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


@pytest.mark.parametrize(
    ("p_rated", "p_rated_ref"),
    (
        (np.finfo(np.float32).tiny, np.finfo(np.float32).max),
        (np.finfo(np.float32).max, np.finfo(np.float32).tiny),
    ),
)
def test_heatpump_rejects_unstable_derived_rc_scaling(
    p_rated: float,
    p_rated_ref: float,
) -> None:
    with pytest.raises(ValueError, match="heat_pump .*normal positive float32"):
        BlockHeatPump.from_config(
            {"p_rated": p_rated, "p_rated_ref": p_rated_ref},
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_heatpump_rejects_unstable_discrete_rc_coefficient() -> None:
    with pytest.raises(ValueError, match="stable convex dynamics"):
        BlockHeatPump.from_config(
            {"r_th": 1.2e-38},
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_unclipped_heatpump_horizon_remains_finite_at_profile_extremes() -> None:
    heat_pump = BlockHeatPump.from_config(
        {"device_safe_clipping": False, "deadband": 2.0},
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    actions = jnp.where(
        jnp.arange(24) % 2 == 0,
        -1.0,
        1.0,
    ).astype(jnp.float32)[:, None]
    outdoor_temperatures = jnp.where(
        jnp.arange(24) % 2 == 0,
        -100.0,
        100.0,
    ).astype(jnp.float32)

    def step_temperature(indoor_temperature, inputs):
        action, outdoor_temperature = inputs
        result = heat_pump.step_temperature(
            indoor_temperature,
            action,
            outdoor_temperature,
        )
        return result.next_phys_state, result

    _, results = jax.lax.scan(
        step_temperature,
        jnp.asarray(20.0, dtype=jnp.float32),
        (actions, outdoor_temperatures),
    )

    _assert_tree_finite(results)


def test_clipped_heatpump_violation_bounds_cover_float32_cancellation() -> None:
    heat_pump = BlockHeatPump.from_config(
        {
            "theta_r": 202781328.0,
            "end_temp_target": 202781328.0,
            "deadband": 17552.046875,
            "p_rated": 1207.5523681640625,
            "p_rated_ref": 850.9317016601562,
            "c_th": 5960390.5,
            "r_th": 0.0018445253372192383,
            "cop": 0.028349092230200768,
            "deg_cost_coeff": 0.0,
            "device_safe_clipping": True,
        },
        dt=1.0,
        episode_length=91,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    _, lower, _, _ = heat_pump.initial_state_bounds()
    result = heat_pump.step_temperature(
        lower,
        jnp.asarray([-1.0], dtype=jnp.float32),
        jnp.asarray(-100.0, dtype=jnp.float32),
    )
    bounds = heat_pump.numeric_bounds().constraints[0]

    assert float(jax.nn.relu(result.raw_temp_margin)) <= float(
        bounds.raw_violation_max
    )
    assert float(jax.nn.relu(result.normalised_temp_margin)) <= float(
        bounds.normalised_violation_max
    )


def test_unclipped_heatpump_violation_bounds_cover_compiled_recurrence() -> None:
    heat_pump = BlockHeatPump.from_config(
        {
            "theta_r": -742.8904418945312,
            "end_temp_target": -742.8904418945312,
            "deadband": 2.9839182388968766e-05,
            "p_rated": 1994265.5,
            "p_rated_ref": 49.41389465332031,
            "c_th": 2.588909149169922,
            "r_th": 1.8444732427597046,
            "cop": 28.41431427001953,
            "deg_cost_coeff": 0.0,
            "device_safe_clipping": False,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    _, lower, _, _ = heat_pump.initial_state_bounds()

    def transition(indoor_temperature, _):
        result = heat_pump.step_temperature(
            indoor_temperature,
            jnp.asarray([1.0], dtype=jnp.float32),
            jnp.asarray(100.0, dtype=jnp.float32),
        )
        return result.next_phys_state, (
            jax.nn.relu(result.raw_temp_margin),
            jax.nn.relu(result.normalised_temp_margin),
        )

    _, (raw_violations, normalised_violations) = jax.jit(
        lambda initial: jax.lax.scan(
            transition,
            initial,
            xs=None,
            length=24,
        )
    )(lower)
    bounds = heat_pump.numeric_bounds().constraints[0]

    assert float(jnp.max(raw_violations)) <= float(bounds.raw_violation_max)
    assert float(jnp.max(normalised_violations)) <= float(
        bounds.normalised_violation_max
    )


def test_heatpump_rejects_terminal_temperature_overflow() -> None:
    with pytest.raises(
        ValueError,
        match="maximum (step violation|terminal temperature difference)",
    ):
        BlockHeatPump.from_config(
            {
                "theta_r": -3.0e38,
                "end_temp_target": 3.0e38,
                "deadband": 1.0,
                "device_safe_clipping": False,
            },
            dt=1.0,
            episode_length=1,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_heatpump_local_cost_is_linear_in_power() -> None:
    heat_pump = BlockHeatPump.from_config(
        {
            "p_rated": 1.0e20,
            "p_rated_ref": 1.0e20,
            "deg_cost_coeff": 1.0e-20,
            "device_safe_clipping": False,
        },
        dt=1.0,
        episode_length=1,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = heat_pump.step_temperature(
        indoor_temp=jnp.asarray(20.0, dtype=jnp.float32),
        raw_action=jnp.asarray([1.0], dtype=jnp.float32),
        outdoor_temp=jnp.asarray(20.0, dtype=jnp.float32),
    )

    _assert_tree_finite(result)
    np.testing.assert_allclose(result.raw_cost, 1.0, rtol=1e-5)


def test_heatpump_rejects_unstable_step_margin_normalisation() -> None:
    with pytest.raises(ValueError, match="normalised step margin"):
        BlockHeatPump.from_config(
            {"deadband": np.finfo(np.float32).tiny},
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


@pytest.mark.parametrize("device_safe_clipping", (True, False))
def test_heatpump_accepted_modes_have_finite_outputs(
    device_safe_clipping: bool,
) -> None:
    heat_pump = BlockHeatPump.from_config(
        {"device_safe_clipping": device_safe_clipping, "deadband": 2.0},
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = heat_pump.step_temperature(
        indoor_temp=jnp.asarray(19.0, dtype=jnp.float32),
        raw_action=jnp.asarray([1.0], dtype=jnp.float32),
        outdoor_temp=jnp.asarray(100.0, dtype=jnp.float32),
        done=jnp.asarray(1.0, dtype=jnp.float32),
    )

    _assert_tree_finite(result)


def test_clipped_heatpump_never_turns_passive_overheating_into_cooling() -> None:
    heat_pump = BlockHeatPump.from_config(
        {"device_safe_clipping": True, "deadband": 2.0},
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    outdoor_temperatures = jnp.asarray([-100.0, 100.0], dtype=jnp.float32)
    actions = jnp.asarray([[1.0], [-1.0]], dtype=jnp.float32)

    def rollout(outdoor_temperature, action):
        def transition(indoor_temperature, step):
            block_step = heat_pump.step_temperature(
                indoor_temp=indoor_temperature,
                raw_action=action,
                outdoor_temp=outdoor_temperature,
                done=step == 23,
            )
            return block_step.next_phys_state, block_step

        return jax.lax.scan(
            transition,
            jnp.asarray(20.0, dtype=jnp.float32),
            jnp.arange(24),
        )[1]

    results = jax.jit(jax.vmap(rollout))(outdoor_temperatures, actions)
    step_bounds, terminal_bounds = heat_pump.numeric_bounds().constraints

    assert bool(jnp.all(results.actual_power >= 0.0))
    assert bool(jnp.all(results.actual_power <= heat_pump.p_rated))
    assert bool(jnp.all(results.net_load_contrib >= 0.0))
    assert float(results.next_phys_state[0, -1]) < heat_pump.theta_r - 2.0
    assert float(results.next_phys_state[1, -1]) > heat_pump.theta_r + 2.0
    assert float(jnp.max(jax.nn.relu(results.raw_temp_margin))) <= float(
        step_bounds.raw_violation_max
    )
    assert float(
        jnp.max(jax.nn.relu(results.normalised_temp_margin))
    ) <= float(step_bounds.normalised_violation_max)
    assert float(jnp.max(jax.nn.relu(results.raw_end_temp_margin))) <= float(
        terminal_bounds.raw_violation_max
    )
    assert float(
        jnp.max(jax.nn.relu(results.normalised_end_temp_margin))
    ) <= float(terminal_bounds.normalised_violation_max)


def test_clipped_heatpump_rejects_distinct_comfort_endpoint_underbound() -> None:
    with pytest.raises(ValueError, match="maximum local cost"):
        BlockHeatPump.from_config(
            {
                "theta_r": 202.8861599545917,
                "end_temp_target": 202.8861599545917,
                "deadband": 8.250714440975748e-06,
                "r_th": 910736274.6130419,
                "c_th": 1483.7192709131277,
                "p_rated": 1.2287713287530968e7,
                "p_rated_ref": 1.2287713287530968e7,
                "cop": 0.006230820015261373,
                "deg_cost_coeff": float(np.float32(8.659752e37)),
                "device_safe_clipping": True,
            },
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_heatpump_rejects_unclipped_temperature_overflow() -> None:
    with pytest.raises(ValueError, match="maximum reachable temperature"):
        BlockHeatPump.from_config(
            {
                "theta_r": 3.0e38,
                "end_temp_target": 3.0e38,
                "deadband": 1.0e30,
                "p_rated": 1.0e19,
                "p_rated_ref": 1.0e19,
                "cop": 2.0e19,
                "c_th": 2.0,
                "r_th": 1.0e37,
                "deg_cost_coeff": 0.0,
            },
            dt=1.0,
            episode_length=1,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


@pytest.mark.parametrize(
    ("block_class", "config"),
    (
        (
            BlockNonControllableDemand,
            {"peak_power_kW": 4.0, "peak_pwer_kW": 5.0},
        ),
        (
            BlockNonControllableSolar,
            {"peak_power_kW": 3.0, "peak_pwer_kW": 5.0},
        ),
        (BlockBattery, {"max_pwer": 5.0}),
        (BlockGen, {"ramp_upp": 0.5}),
        (BlockHeatPump, {"deadban": 1.0}),
    ),
)
def test_builtin_device_parsers_reject_unknown_keys(
    block_class: type,
    config: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        block_class.from_config(
            config,
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_device_safe_clipping_requires_a_boolean() -> None:
    with pytest.raises(TypeError, match="device_safe_clipping must be bool"):
        BlockBattery.from_config(
            {"device_safe_clipping": "real"},
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_heatpump_heating_raises_temperature():
    """Full heating action from a cold start should raise indoor temperature."""
    hp = make_heat_pump(theta_r=20.0, p_rated=5.6, cop=2.5, deadband=2.0, dt=1.0)
    cold_temp = 15.0
    state = make_state(indoor_temp=[cold_temp], outdoor_temp=[5.0])
    action = jnp.array([1.0])  # full heat

    result = hp.step(
        state,
        action,
        device_index=0,
        profile_values=_heat_pump_profile(state),
    )

    assert float(result.next_phys_state) > cold_temp


def test_heatpump_no_action_cools_toward_outdoor():
    """With no heating and cold outdoor temperature, indoor temperature should fall."""
    hp = make_heat_pump(theta_r=20.0, p_rated=5.6, cop=2.5, deadband=5.0, dt=1.0)
    warm_temp = 22.0
    outdoor = 0.0

    # Exercise the thermal equation directly with a cold outdoor temperature.
    result = hp.step_temperature(
        indoor_temp=jnp.array(warm_temp),
        raw_action=jnp.array([-1.0]),  # minimum action → zero power
        outdoor_temp=jnp.array(outdoor),
    )
    assert float(result.next_phys_state) < warm_temp


def test_heatpump_comfort_violation_outside_deadband():
    """
    Temperature outside the comfort band should produce a nonzero comfort violation.
    Temperature inside the band should produce zero violation.
    """
    hp = make_heat_pump(theta_r=20.0, deadband=1.0, dt=1.0)

    # Far outside comfort band (very cold room, outdoor colder still)
    result_vio = hp.step_temperature(
        indoor_temp=jnp.array(10.0),
        raw_action=jnp.array([-1.0]),  # no heating
        outdoor_temp=jnp.array(0.0),
    )
    # Inside comfort band: no heating, outdoor == indoor → zero temp delta → no violation
    result_ok = hp.step_temperature(
        indoor_temp=jnp.array(20.0),
        raw_action=jnp.array([-1.0]),
        outdoor_temp=jnp.array(20.0),
    )

    assert float(jax.nn.relu(result_vio.raw_temp_margin)) > 0.0
    assert float(jax.nn.relu(result_ok.raw_temp_margin)) == 0.0


def test_heatpump_actual_power_nonnegative():
    """Heat pumps can only consume power (actual_power >= 0)."""
    hp = make_heat_pump(theta_r=20.0, p_rated=5.6, cop=2.5, deadband=2.0, dt=1.0)
    state = make_state(indoor_temp=[20.0], outdoor_temp=[15.0])

    for action_val in [-1.0, 0.0, 0.5, 1.0]:
        result = hp.step(
            state,
            jnp.array([action_val]),
            device_index=0,
            profile_values=_heat_pump_profile(state),
        )
        assert float(result.actual_power) >= -1e-5, (
            f"negative power at action={action_val}"
        )


def test_heatpump_contribution_excludes_household_baseline():
    """Heat-pump net load contains only electrical heating power."""
    hp = make_heat_pump()
    state = make_state(
        demand=[8.0],
        solar=[3.0],
        indoor_temp=[20.0],
        outdoor_temp=[20.0],
    )

    result = hp.step(
        state,
        jnp.asarray([-1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=_heat_pump_profile(state),
    )

    assert float(result.net_load_contrib) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# BlockGen
# ---------------------------------------------------------------------------


def test_generator_rejects_unstable_ramp_normalisation() -> None:
    with pytest.raises(ValueError, match="normalised ramp violation"):
        BlockGen.from_config(
            {
                "p_max": 1.0e30,
                "ramp_up": 1.0e-45,
                "ramp_down": 1.0e-45,
                "cost_coeff_linear": 0.0,
                "cost_coeff_quad": 0.0,
            },
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_generator_precomputed_ramp_normalisation_avoids_xla_underflow() -> None:
    generator = BlockGen.from_config(
        {
            "p_min": 0.0,
            "p_max": float(np.float32(1.1095732e-20)),
            "ramp_up": 0.0,
            "ramp_down": float(np.float32(1.7988461e-20)),
            "cost_coeff_linear": 0.0,
            "cost_coeff_quad": 0.0,
            "device_safe_clipping": True,
        },
        dt=float(np.float32(648.19617)),
        episode_length=65801,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    state = make_state(gen_p=[0.0])
    action = jnp.asarray([1.0], dtype=jnp.float32)

    eager = generator.step(
        state,
        action,
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    compiled = jax.jit(
        lambda: generator.step(
            state,
            action,
            device_index=0,
            profile_values=EMPTY_PROFILE_VALUES,
        )
    )()

    _assert_tree_finite(eager)
    _assert_tree_finite(compiled)
    np.testing.assert_allclose(
        compiled.normalised_ramp_margin,
        eager.normalised_ramp_margin,
        rtol=1e-6,
    )


def test_generator_ramp_bound_covers_gpu_fast_division() -> None:
    generator = BlockGen.from_config(
        {
            "p_min": 0.0,
            "p_max": float(np.float32(1.7227464e15)),
            "ramp_up": 0.0,
            "ramp_down": float(np.float32(0.24339135)),
            "cost_coeff_linear": 0.0,
            "cost_coeff_quad": 0.0,
            "device_safe_clipping": True,
        },
        dt=float(np.float32(0.0010481871)),
        episode_length=10703,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    state = make_state(gen_p=[0.0])
    action = jnp.asarray([1.0], dtype=jnp.float32)

    result = jax.jit(
        lambda: generator.step(
            state,
            action,
            device_index=0,
            profile_values=EMPTY_PROFILE_VALUES,
        )
    )()
    declared = generator.numeric_bounds().constraints[0]

    assert bool(jnp.isfinite(result.normalised_ramp_margin))
    assert bool(
        jax.nn.relu(result.normalised_ramp_margin)
        <= declared.normalised_violation_max
    )


def test_generator_stable_cost_avoids_irrelevant_square_overflow() -> None:
    generator = BlockGen.from_config(
        {
            "p_max": 1.0e20,
            "ramp_up": 1.0,
            "ramp_down": 1.0,
            "cost_coeff_quad": 1.0e-20,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = generator.step(
        make_state(gen_p=[0.0]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert all(
        np.isfinite(np.asarray(leaf)).all()
        for leaf in jax.tree.leaves(result)
    )


def test_generator_rejects_overflowing_maximum_fuel_cost() -> None:
    with pytest.raises(ValueError, match="maximum fuel cost"):
        BlockGen.from_config(
            {"p_max": 1.0e20, "cost_coeff_linear": 1.0e20},
            dt=1.0,
            episode_length=24,
            capacity_scale=1.0,
            default_action_type="continuous",
        )


def test_generator_stable_cost_scales_large_coefficients_before_adding() -> None:
    generator = BlockGen.from_config(
        {
            "p_max": 1.0e-30,
            "ramp_up": 1.0,
            "ramp_down": 1.0,
            "cost_coeff_linear": 3.0e38,
            "cost_coeff_quad": 3.0e38,
            "device_safe_clipping": False,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = generator.step(
        make_state(gen_p=[0.0]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert bool(jnp.isfinite(result.raw_cost))


def test_generator_decode_preserves_float32_power_endpoint() -> None:
    p_min = float(np.float32(197.63547))
    p_max = float(np.float32(861.92487))
    generator = BlockGen.from_config(
        {
            "p_min": p_min,
            "p_max": p_max,
            "ramp_up": 1.0,
            "ramp_down": 1.0,
            "cost_coeff_linear": float(np.float32(3.947935e35)),
            "cost_coeff_quad": 0.0,
            "device_safe_clipping": False,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = generator.step(
        make_state(gen_p=[p_min]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    _assert_tree_finite(result)
    np.testing.assert_array_equal(result.actual_power, generator.p_max)


def test_generator_cost_bound_covers_batched_xla_rounding() -> None:
    generator = BlockGen.from_config(
        {
            "p_min": float(np.float32(4447.14404296875)),
            "p_max": float(np.float32(18263.50390625)),
            "ramp_up": float(np.float32(14.530182838439941)),
            "ramp_down": float(np.float32(0.14515797793865204)),
            "cost_coeff_linear": float(np.float32(0.31208503246307373)),
            "cost_coeff_quad": float(np.float32(0.0005945224547758698)),
            "device_safe_clipping": False,
        },
        dt=1.0,
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    batched_generators = jax.tree.map(
        lambda *values: jnp.stack(values),
        generator,
        generator,
    )
    state = make_state(gen_p=[float(generator.p_min)])
    action = jnp.asarray([1.0], dtype=jnp.float32)

    costs = jax.jit(
        jax.vmap(
            lambda block: block.step(
                state,
                action,
                device_index=0,
                profile_values=EMPTY_PROFILE_VALUES,
            ).raw_cost
        )
    )(batched_generators)

    assert bool(jnp.all(jnp.isfinite(costs)))
    assert bool(jnp.all(costs <= generator.numeric_bounds().local_cost_abs))


def test_generator_cost_bound_covers_gpu_fast_division_endpoint() -> None:
    generator = BlockGen.from_config(
        {
            "p_min": 0.0,
            "p_max": float(np.float32(0.00083000405)),
            "ramp_up": 1.0,
            "ramp_down": 1.0,
            "cost_coeff_linear": float(np.float32(836573.7)),
            "cost_coeff_quad": float(np.float32(1.0514668e6)),
            "device_safe_clipping": False,
        },
        dt=float(np.float32(0.35889065)),
        episode_length=24,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    state = make_state(gen_p=[0.0])
    action = jnp.asarray([1.0], dtype=jnp.float32)

    cost = jax.jit(
        lambda: generator.step(
            state,
            action,
            device_index=0,
            profile_values=EMPTY_PROFILE_VALUES,
        ).raw_cost
    )()

    assert bool(jnp.isfinite(cost))
    assert bool(cost <= generator.numeric_bounds().local_cost_abs)


def test_generator_scales_cost_terms_by_timestep_before_adding() -> None:
    generator = BlockGen.from_config(
        {
            "p_max": 1.0,
            "ramp_up": 1.0,
            "ramp_down": 1.0,
            "cost_coeff_linear": 2.0e38,
            "cost_coeff_quad": 2.0e38,
            "device_safe_clipping": False,
        },
        dt=0.1,
        episode_length=1,
        capacity_scale=1.0,
        default_action_type="continuous",
    )
    result = generator.step(
        make_state(gen_p=[0.0]),
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert bool(jnp.isfinite(result.raw_cost))


def test_gen_ramp_limits_output_change():
    """
    Generator should not be able to jump from 0 to full output in one step
    when ramp limits are tight.
    """
    # ramp_up = 0.1 means max delta per step = 0.1 * p_max * dt = 0.1 * 10 * 1 = 1 kW
    gen = make_gen(p_min=0.0, p_max=10.0, ramp_up=0.1, ramp_down=0.1, dt=1.0)
    state = make_state(gen_p=[0.0])
    action = jnp.array([1.0])  # request full output

    result = gen.step(
        state,
        action,
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    max_step = 0.1 * 10.0 * 1.0  # ramp_up * p_max * dt
    assert float(result.next_phys_state) <= max_step + 1e-4


def test_gen_ramp_violation_penalizes_reward():
    """When ramp limit prevents reaching target, reward should be penalised vs free case."""
    gen_limited = make_gen(p_min=0.0, p_max=10.0, ramp_up=0.05, ramp_down=0.05, dt=1.0)
    gen_free = make_gen(p_min=0.0, p_max=10.0, ramp_up=1.0, ramp_down=1.0, dt=1.0)

    state = make_state(gen_p=[0.0], demand=[5.0], solar=[0.0], p_imp=[0.3], p_exp=[0.1])
    action = jnp.array([1.0])

    result_limited = gen_limited.step(
        state,
        action,
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    result_free = gen_free.step(
        state,
        action,
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    # The ramp-limited generator has nonzero ramp violation; free one does not
    assert float(jax.nn.relu(result_limited.raw_ramp_margin)) > 0.0
    assert float(jax.nn.relu(result_free.raw_ramp_margin)) == pytest.approx(
        0.0, abs=1e-5
    )


def test_gen_output_clipped_to_pmin_pmax():
    """Generator output should stay within [p_min, p_max] even with extreme ramp."""
    gen = make_gen(p_min=2.0, p_max=8.0, ramp_up=10.0, ramp_down=10.0, dt=1.0)
    state = make_state(gen_p=[5.0])

    result_max = gen.step(
        state,
        jnp.array([1.0]),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    result_min = gen.step(
        state,
        jnp.array([-1.0]),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert float(result_max.next_phys_state) <= 8.0 + 1e-4
    assert float(result_min.next_phys_state) >= 2.0 - 1e-4


def test_gen_contribution_excludes_household_baseline():
    """Generator net load contains only negative generator output."""
    gen = make_gen(p_min=0.0, ramp_up=1.0, ramp_down=1.0)
    state = make_state(gen_p=[0.0], demand=[8.0], solar=[3.0])

    result = gen.step(
        state,
        jnp.asarray([-1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )

    assert float(result.net_load_contrib) == pytest.approx(0.0)


def test_signed_margins_preserve_block_physics_costs_and_constraints():
    """Margins preserve physical violations while costs remain separate."""
    battery = make_battery(capacity=10.0, max_power=5.0)
    battery_state = make_state(soc=[9.5], t=23, episode_length=24)
    battery_result = battery.step(
        battery_state,
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    battery_unclipped_soc = 9.5 + 5.0 * battery.charge_eff * battery.dt
    old_battery_violation = jax.nn.relu(
        battery_unclipped_soc - battery.battery_capacity
    ) + jax.nn.relu(-battery_unclipped_soc)
    old_battery_end_violation = jax.nn.relu(
        battery.end_soc_target - battery_result.next_phys_state
    )
    old_battery_cost = (
        jnp.abs(battery_result.actual_power)
        * battery.deg_cost_coeff
        * battery.dt
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.raw_soc_margin),
        old_battery_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.normalised_soc_margin),
        old_battery_violation / battery.max_power / battery.episode_length,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.raw_end_soc_margin),
        old_battery_end_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.normalised_end_soc_margin),
        old_battery_end_violation / battery.end_soc_target,
    )
    np.testing.assert_allclose(battery_result.raw_cost, old_battery_cost)
    np.testing.assert_allclose(battery_result.next_phys_state, 10.0)

    heat_pump = make_heat_pump(theta_r=20.0, deadband=1.0, dt=1.0)
    heat_pump_result = heat_pump.step_temperature(
        indoor_temp=jnp.asarray(10.0, dtype=jnp.float32),
        raw_action=jnp.asarray(-1.0, dtype=jnp.float32),
        outdoor_temp=jnp.asarray(0.0, dtype=jnp.float32),
        done=jnp.asarray(1.0, dtype=jnp.float32),
    )
    old_unclipped_temp = (
        heat_pump.thermal_beta * 10.0
        + heat_pump.thermal_alpha * 0.0
    )
    old_temp_violation = jax.nn.relu(
        heat_pump.theta_r - heat_pump.deadband - old_unclipped_temp
    ) + jax.nn.relu(
        old_unclipped_temp - heat_pump.theta_r - heat_pump.deadband
    )
    old_end_temp_violation = jax.nn.relu(
        heat_pump.end_temp_target - heat_pump_result.next_phys_state
    )
    old_heat_pump_cost = (
        jnp.abs(heat_pump_result.actual_power)
        * heat_pump.deg_cost_coeff
        * heat_pump.dt
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.raw_temp_margin),
        old_temp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.normalised_temp_margin),
        old_temp_violation / heat_pump.deadband / heat_pump.episode_length,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.raw_end_temp_margin),
        old_end_temp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.normalised_end_temp_margin),
        old_end_temp_violation / heat_pump.deadband,
    )
    np.testing.assert_allclose(heat_pump_result.raw_cost, old_heat_pump_cost)

    generator = make_gen(
        p_min=0.0,
        p_max=10.0,
        ramp_up=0.1,
        ramp_down=0.1,
        dt=1.0,
    )
    generator_state = make_state(gen_p=[0.0])
    generator_result = generator.step(
        generator_state,
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    target_power = generator.decode_action(jnp.asarray([1.0], dtype=jnp.float32))
    old_ramp_violation = jnp.abs(target_power - generator_result.next_phys_state)
    old_fuel_cost = (
        generator.cost_coeff_linear * generator_result.actual_power
        + generator.cost_coeff_quad
        / generator.p_max
        * generator_result.actual_power**2
    ) * generator.dt
    np.testing.assert_allclose(
        jax.nn.relu(generator_result.raw_ramp_margin),
        old_ramp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(generator_result.normalised_ramp_margin),
        old_ramp_violation
        / (
            (generator.ramp_up + generator.ramp_down)
            / 2
            * generator.p_max
            * generator.episode_length
        ),
    )
    np.testing.assert_allclose(generator_result.raw_cost, old_fuel_cost)

    unclipped_generator = generator.replace(device_safe_clipping=False)
    unclipped_result = unclipped_generator.step(
        generator_state,
        jnp.asarray([1.0], dtype=jnp.float32),
        device_index=0,
        profile_values=EMPTY_PROFILE_VALUES,
    )
    np.testing.assert_allclose(unclipped_result.next_phys_state, target_power)
    assert float(unclipped_result.next_phys_state) > float(
        generator_result.next_phys_state
    )
    np.testing.assert_allclose(
        unclipped_result.raw_ramp_margin,
        generator_result.raw_ramp_margin,
    )
    np.testing.assert_allclose(
        unclipped_result.normalised_ramp_margin,
        generator_result.normalised_ramp_margin,
    )

def test_combined_margin_preserves_simultaneous_violation_magnitude():
    margin = _combine_two_sided_margin(
        jnp.asarray(0.1, dtype=jnp.float32),
        jnp.asarray(0.2, dtype=jnp.float32),
    )

    np.testing.assert_allclose(margin, 0.3)
    np.testing.assert_allclose(jax.nn.relu(margin), 0.3)
