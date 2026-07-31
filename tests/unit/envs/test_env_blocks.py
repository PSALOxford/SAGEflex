"""
Tests for individual env blocks: BlockBattery, BlockHeatPump, BlockGen, BlockNetworkSimple.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs.env_blocks import (
    BlockBattery,
    BlockGen,
    BlockHeatPump,
    BlockNetworkSimple,
    BlockNonControllableDemand,
    BlockNonControllableSolar,
    State,
    _combine_two_sided_margins,
    interpretable_efficiency_curve,
)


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
) -> State:
    """Build a minimal HEMS State for block-level tests."""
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
    return State(
        t=t,
        step_count=t,
        soc=soc,
        indoor_temp=indoor_temp,
        gen_p_prev=gen_p,
        outdoor_temp=outdoor_temp,
        substation_power=jnp.array(0.0, dtype=jnp.float32),
        demand=demand,
        solar=solar,
        p_imp=p_imp,
        p_exp=p_exp,
        init_soc=soc,
        init_indoor_temp=indoor_temp,
        episode_length=episode_length,
        overflow_penalty_coeff=0.0,
    )


def make_battery(
    capacity=10.0,
    max_power=5.0,
    end_soc_target=5.0,
    dt=1.0,
    charge_eff=0.95,
    discharge_eff=0.95,
) -> BlockBattery:
    return BlockBattery(
        battery_capacity=jnp.array(capacity, dtype=jnp.float32),
        max_power=jnp.array(max_power, dtype=jnp.float32),
        end_soc_target=jnp.array(end_soc_target, dtype=jnp.float32),
        charge_eff=charge_eff,
        discharge_eff=discharge_eff,
        dt=dt,
        episode_length=24.0,
    )


def make_heat_pump(
    theta_r=20.0, p_rated=5.6, cop=2.5, deadband=1.0, dt=1.0
) -> BlockHeatPump:
    return BlockHeatPump(
        theta_r=theta_r,
        p_rated=p_rated,
        cop=cop,
        deadband=deadband,
        dt=dt,
        episode_length=24.0,
    )


def make_gen(p_min=0.0, p_max=10.0, ramp_up=0.1, ramp_down=0.1, dt=1.0) -> BlockGen:
    return BlockGen(
        p_min=jnp.array(p_min, dtype=jnp.float32),
        p_max=jnp.array(p_max, dtype=jnp.float32),
        ramp_up=jnp.array(ramp_up, dtype=jnp.float32),
        ramp_down=jnp.array(ramp_down, dtype=jnp.float32),
        dt=dt,
        episode_length=24.0,
    )


def test_efficiency_curve_boundary_values():
    """Efficiency at full load should equal eta_1; at zero load should equal eta_0."""
    eta_1, eta_0, k = 90.0, 30.0, 5.0

    eff_full = interpretable_efficiency_curve(jnp.array(1.0), eta_1, eta_0, k)
    eff_zero = interpretable_efficiency_curve(jnp.array(0.0), eta_1, eta_0, k)

    np.testing.assert_allclose(float(eff_full), eta_1 / 100.0, atol=1e-5)
    np.testing.assert_allclose(float(eff_zero), eta_0 / 100.0, atol=1e-5)


def test_efficiency_curve_symmetric_about_zero():
    """Efficiency curve is symmetric: x and -x should give the same efficiency."""
    x = jnp.array(0.6)
    eff_pos = interpretable_efficiency_curve(x, 90.0, 30.0, 5.0)
    eff_neg = interpretable_efficiency_curve(-x, 90.0, 30.0, 5.0)
    np.testing.assert_allclose(float(eff_pos), float(eff_neg), atol=1e-6)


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

    device_indices = jnp.arange(state.demand.shape[0], dtype=jnp.int32)
    demand = BlockNonControllableDemand.step_batch((), state, device_indices)
    solar = BlockNonControllableSolar.step_batch((), state, device_indices)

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
    action = jnp.array([[1.0]])  # full charge

    result = bat.step(state, action, bat_idx=0)

    expected_soc = init_soc + max_power * 0.95 * dt
    np.testing.assert_allclose(float(result.next_phys_state), expected_soc, atol=1e-4)
    assert float(result.net_load_contrib) > 0.0  # battery charging draws from grid


def test_battery_discharging_decreases_soc():
    """Full negative action should decrease SoC and contribute negative net load."""
    bat = make_battery(capacity=10.0, max_power=5.0, dt=1.0, discharge_eff=0.95)
    init_soc = 8.0
    state = make_state(soc=[init_soc])
    action = jnp.array([[-1.0]])  # full discharge

    result = bat.step(state, action, bat_idx=0)

    assert float(result.next_phys_state) < init_soc
    assert float(result.net_load_contrib) < 0.0


def test_battery_soc_clamped_within_bounds():
    """SoC should never exceed capacity or go below 0 in real simulation mode."""
    bat = make_battery(capacity=10.0, max_power=5.0, dt=1.0)

    # Try to overcharge from near-full
    state_full = make_state(soc=[9.9])
    result_over = bat.step(state_full, jnp.array([[1.0]]), bat_idx=0)
    assert float(result_over.next_phys_state) <= 10.0 + 1e-5

    # Try to over-discharge from near-empty
    state_empty = make_state(soc=[0.1])
    result_under = bat.step(state_empty, jnp.array([[-1.0]]), bat_idx=0)
    assert float(result_under.next_phys_state) >= -1e-5


def test_battery_end_penalty_fires_only_on_done():
    """
    End-of-episode SoC penalty should only appear at the last step.
    Battery starts below target; reward should be lower (more negative) at done=True.
    """
    bat = make_battery(capacity=10.0, max_power=5.0, end_soc_target=5.0, dt=1.0)
    # SoC below target, zero action
    action = jnp.array([[0.0]])

    state_mid = make_state(soc=[2.0], t=10, episode_length=24)
    state_done = make_state(soc=[2.0], t=23, episode_length=24)  # last step

    result_mid = bat.step(state_mid, action, bat_idx=0)
    result_done = bat.step(state_done, action, bat_idx=0)

    assert float(result_done.reward) < float(result_mid.reward)
    assert float(result_done.raw_end_soc_vio) > 0.0
    assert float(result_mid.raw_end_soc_vio) == 0.0
    np.testing.assert_allclose(
        jax.nn.relu(result_done.raw_end_soc_margin),
        result_done.raw_end_soc_vio,
    )
    np.testing.assert_allclose(
        jax.nn.relu(result_done.normalised_end_soc_margin),
        result_done.normalised_end_soc_vio,
    )


def test_battery_discharge_produces_negative_net_load_contrib():
    """
    Battery discharging should produce a negative net_load_contrib (export to grid).
    The battery block reward only includes degradation cost, not export revenue —
    export revenue is accounted for at the environment (HEMS/DistNetEnv) level.
    """
    bat = make_battery(capacity=10.0, max_power=5.0, dt=1.0)
    state = make_state(soc=[8.0], p_exp=[0.5], demand=[0.0], solar=[0.0])

    result_idle = bat.step(state, jnp.array([[0.0]]), bat_idx=0)
    result_discharge = bat.step(state, jnp.array([[-1.0]]), bat_idx=0)

    # Discharging incurs degradation cost; idle does not
    assert float(result_discharge.reward) < float(result_idle.reward)
    # Discharging reduces net load (export to grid → negative contribution)
    assert float(result_discharge.net_load_contrib) < float(result_idle.net_load_contrib)


def test_battery_contribution_excludes_household_baseline():
    """Battery net load contains only battery power."""
    bat = make_battery()
    state = make_state(demand=[8.0], solar=[3.0])

    result = bat.step(state, jnp.asarray([[0.0]], dtype=jnp.float32), bat_idx=0)

    assert float(result.net_load_contrib) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# BlockHeatPump
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "legacy_key",
    ("comfort_penalty_coeff", "comfort_end_penalty_coeff"),
)
def test_heatpump_from_config_rejects_obsolete_penalty_keys(legacy_key):
    with pytest.raises(ValueError, match="obsolete penalty keys"):
        BlockHeatPump.from_config(
            {legacy_key: 2.0},
            dt=1.0,
            episode_length=24,
            capacity_scaler=1.0,
            default_action_type="continuous",
        )


def test_heatpump_heating_raises_temperature():
    """Full heating action from a cold start should raise indoor temperature."""
    hp = make_heat_pump(theta_r=20.0, p_rated=5.6, cop=2.5, deadband=2.0, dt=1.0)
    cold_temp = 15.0
    state = make_state(indoor_temp=[cold_temp], outdoor_temp=[5.0])
    action = jnp.array([[1.0]])  # full heat

    result = hp.step(state, action, hp_idx=0)

    assert float(result.next_phys_state) > cold_temp


def test_heatpump_no_action_cools_toward_outdoor():
    """With no heating and cold outdoor temperature, indoor temperature should fall."""
    hp = make_heat_pump(theta_r=20.0, p_rated=5.6, cop=2.5, deadband=5.0, dt=1.0)
    warm_temp = 22.0
    outdoor = 0.0

    # Use step_temperature directly so we can pass a very cold outdoor and no clipping interference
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
        comfort_penalty_coeff=jnp.array(1.0),
    )
    # Inside comfort band: no heating, outdoor == indoor → zero temp delta → no violation
    result_ok = hp.step_temperature(
        indoor_temp=jnp.array(20.0),
        raw_action=jnp.array([-1.0]),
        outdoor_temp=jnp.array(20.0),
        comfort_penalty_coeff=jnp.array(1.0),
    )

    assert float(result_vio.raw_temp_vio) > 0.0
    assert float(result_ok.raw_temp_vio) == 0.0


def test_heatpump_actual_power_nonnegative():
    """Heat pumps can only consume power (actual_power >= 0)."""
    hp = make_heat_pump(theta_r=20.0, p_rated=5.6, cop=2.5, deadband=2.0, dt=1.0)
    state = make_state(indoor_temp=[20.0], outdoor_temp=[15.0])

    for action_val in [-1.0, 0.0, 0.5, 1.0]:
        result = hp.step(state, jnp.array([[action_val]]), hp_idx=0)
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

    result = hp.step(state, jnp.asarray([[-1.0]], dtype=jnp.float32), hp_idx=0)

    assert float(result.net_load_contrib) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# BlockGen
# ---------------------------------------------------------------------------


def test_gen_ramp_limits_output_change():
    """
    Generator should not be able to jump from 0 to full output in one step
    when ramp limits are tight.
    """
    # ramp_up = 0.1 means max delta per step = 0.1 * p_max * dt = 0.1 * 10 * 1 = 1 kW
    gen = make_gen(p_min=0.0, p_max=10.0, ramp_up=0.1, ramp_down=0.1, dt=1.0)
    state = make_state(gen_p=[0.0])
    action = jnp.array([[1.0]])  # request full output

    result = gen.step(state, action, gen_idx=0)

    max_step = 0.1 * 10.0 * 1.0  # ramp_up * p_max * dt
    assert float(result.next_phys_state) <= max_step + 1e-4


def test_gen_ramp_violation_penalizes_reward():
    """When ramp limit prevents reaching target, reward should be penalised vs free case."""
    gen_limited = make_gen(p_min=0.0, p_max=10.0, ramp_up=0.05, ramp_down=0.05, dt=1.0)
    gen_free = make_gen(p_min=0.0, p_max=10.0, ramp_up=1.0, ramp_down=1.0, dt=1.0)

    state = make_state(gen_p=[0.0], demand=[5.0], solar=[0.0], p_imp=[0.3], p_exp=[0.1])
    action = jnp.array([[1.0]])

    result_limited = gen_limited.step(state, action, gen_idx=0)
    result_free = gen_free.step(state, action, gen_idx=0)

    # The ramp-limited generator has nonzero ramp violation; free one does not
    assert float(result_limited.raw_ramp_vio) > 0.0
    assert float(result_free.raw_ramp_vio) == pytest.approx(0.0, abs=1e-5)


def test_gen_output_clipped_to_pmin_pmax():
    """Generator output should stay within [p_min, p_max] even with extreme ramp."""
    gen = make_gen(p_min=2.0, p_max=8.0, ramp_up=10.0, ramp_down=10.0, dt=1.0)
    state = make_state(gen_p=[5.0])

    result_max = gen.step(state, jnp.array([[1.0]]), gen_idx=0)
    result_min = gen.step(state, jnp.array([[-1.0]]), gen_idx=0)

    assert float(result_max.next_phys_state) <= 8.0 + 1e-4
    assert float(result_min.next_phys_state) >= 2.0 - 1e-4


def test_gen_contribution_excludes_household_baseline():
    """Generator net load contains only negative generator output."""
    gen = make_gen(p_min=0.0, ramp_up=1.0, ramp_down=1.0)
    state = make_state(gen_p=[0.0], demand=[8.0], solar=[3.0])

    result = gen.step(state, jnp.asarray([[-1.0]], dtype=jnp.float32), gen_idx=0)

    assert float(result.net_load_contrib) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# BlockNetworkSimple
# ---------------------------------------------------------------------------


def test_network_simple_no_penalty_within_cap():
    """When total load is within capacity limits, there should be no penalty."""
    net = BlockNetworkSimple.create(substation_cap=20.0, substation_cap_reverse=10.0)
    agent_loads = jnp.array([3.0, 4.0, 5.0], dtype=jnp.float32)  # total = 12 < 20
    state = make_state(num_devices=3).replace(overflow_penalty_coeff=1.0)

    result = net.step(state, agent_loads)

    np.testing.assert_allclose(
        float(result.next_phys_state[1]), 0.0, atol=1e-5
    )  # no forward penalty
    np.testing.assert_allclose(
        float(result.next_phys_state[2]), 0.0, atol=1e-5
    )  # no reverse penalty


def test_network_simple_forward_overload_penalty():
    """Total import above cap should produce a positive penalty proportional to the excess."""
    net = BlockNetworkSimple.create(substation_cap=10.0, substation_cap_reverse=5.0)
    agent_loads = jnp.array([6.0, 7.0], dtype=jnp.float32)  # total = 13, excess = 3
    state = make_state(num_devices=2).replace(overflow_penalty_coeff=2.0)

    result = net.step(state, agent_loads)

    substation_net, forward_pen, reverse_pen = result.next_phys_state
    np.testing.assert_allclose(float(substation_net), 13.0, atol=1e-4)
    np.testing.assert_allclose(
        float(forward_pen), 3.0 * 2.0, atol=1e-4
    )  # excess * coeff
    np.testing.assert_allclose(float(reverse_pen), 0.0, atol=1e-5)


def test_network_simple_reverse_overload_penalty():
    """Large net export (negative total load) above reverse cap triggers reverse penalty."""
    net = BlockNetworkSimple.create(substation_cap=10.0, substation_cap_reverse=5.0)
    agent_loads = jnp.array(
        [-4.0, -5.0], dtype=jnp.float32
    )  # total = -9, excess export = 4
    state = make_state(num_devices=2).replace(overflow_penalty_coeff=1.5)

    result = net.step(state, agent_loads)

    _, forward_pen, reverse_pen = result.next_phys_state
    np.testing.assert_allclose(float(forward_pen), 0.0, atol=1e-5)
    np.testing.assert_allclose(float(reverse_pen), 4.0 * 1.5, atol=1e-4)


def test_signed_margins_preserve_pre_phase_zero_block_equations():
    """Margins reproduce the established block violations, states, and rewards."""
    battery = make_battery(capacity=10.0, max_power=5.0)
    battery_state = make_state(soc=[9.5], t=23, episode_length=24)
    battery_result = battery.step(
        battery_state,
        jnp.asarray([[1.0]], dtype=jnp.float32),
        bat_idx=0,
    )
    battery_unclipped_soc = 9.5 + 5.0 * battery.charge_eff * battery.dt
    old_battery_violation = jax.nn.relu(
        battery_unclipped_soc - battery.battery_capacity
    ) + jax.nn.relu(-battery_unclipped_soc)
    old_battery_end_violation = jax.nn.relu(
        battery.end_soc_target - battery_result.next_phys_state
    )
    old_battery_reward = -(
        jnp.abs(battery_result.actual_power)
        * battery.deg_cost_coeff
        * battery.dt
        + old_battery_violation * battery.soc_t_penalty_coeff
        + old_battery_end_violation * battery.soc_end_penalty_coeff
    )
    np.testing.assert_allclose(
        battery_result.raw_soc_vio,
        old_battery_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.raw_soc_margin),
        old_battery_violation,
    )
    np.testing.assert_allclose(
        battery_result.normalised_soc_vio,
        old_battery_violation / battery.max_power / battery.episode_length,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.normalised_soc_margin),
        battery_result.normalised_soc_vio,
    )
    np.testing.assert_allclose(
        battery_result.raw_end_soc_vio,
        old_battery_end_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.raw_end_soc_margin),
        old_battery_end_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(battery_result.normalised_end_soc_margin),
        battery_result.normalised_end_soc_vio,
    )
    np.testing.assert_allclose(battery_result.reward, old_battery_reward)
    np.testing.assert_allclose(battery_result.next_phys_state, 10.0)

    heat_pump = make_heat_pump(theta_r=20.0, deadband=1.0, dt=1.0)
    heat_pump_result = heat_pump.step_temperature(
        indoor_temp=jnp.asarray(10.0, dtype=jnp.float32),
        raw_action=jnp.asarray(-1.0, dtype=jnp.float32),
        outdoor_temp=jnp.asarray(0.0, dtype=jnp.float32),
        done=jnp.asarray(1.0, dtype=jnp.float32),
    )
    r_eff, c_eff = heat_pump._scaled_rc()
    old_unclipped_temp = 10.0 + heat_pump.dt / c_eff * (
        (0.0 - 10.0) / r_eff
    )
    old_temp_violation = jax.nn.relu(
        heat_pump.theta_r - heat_pump.deadband - old_unclipped_temp
    ) + jax.nn.relu(
        old_unclipped_temp - heat_pump.theta_r - heat_pump.deadband
    )
    old_end_temp_violation = jax.nn.relu(
        heat_pump.end_temp_target - heat_pump_result.next_phys_state
    )
    old_heat_pump_reward = -(
        jnp.abs(heat_pump_result.actual_power)
        * heat_pump.deg_cost_coeff
        * heat_pump.dt
        + old_temp_violation * heat_pump.comfort_penalty_coeff
        + old_end_temp_violation * heat_pump.comfort_end_penalty_coeff
    )
    np.testing.assert_allclose(
        heat_pump_result.raw_temp_vio,
        old_temp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.raw_temp_margin),
        old_temp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.normalised_temp_margin),
        heat_pump_result.normalised_temp_vio,
    )
    np.testing.assert_allclose(
        heat_pump_result.raw_end_temp_vio,
        old_end_temp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.raw_end_temp_margin),
        old_end_temp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(heat_pump_result.normalised_end_temp_margin),
        heat_pump_result.normalised_end_temp_vio,
    )
    np.testing.assert_allclose(heat_pump_result.reward, old_heat_pump_reward)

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
        jnp.asarray([[1.0]], dtype=jnp.float32),
        gen_idx=0,
    )
    target_power = generator.decode_action(jnp.asarray([1.0], dtype=jnp.float32))
    old_ramp_violation = jnp.abs(target_power - generator_result.next_phys_state)
    old_fuel_cost = (
        generator.cost_coeff_linear * generator_result.actual_power
        + generator.cost_coeff_quad
        / generator.p_max
        * generator_result.actual_power**2
    ) * generator.dt
    old_generator_reward = -(
        old_fuel_cost + old_ramp_violation * generator.ramp_penalty_coeff
    )
    np.testing.assert_allclose(
        generator_result.raw_ramp_vio,
        old_ramp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(generator_result.raw_ramp_margin),
        old_ramp_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(generator_result.normalised_ramp_margin),
        generator_result.normalised_ramp_vio,
    )
    np.testing.assert_allclose(generator_result.reward, old_generator_reward)

    virtual_generator = generator.replace(sim_real="virtual")
    virtual_result = virtual_generator.step(
        generator_state,
        jnp.asarray([[1.0]], dtype=jnp.float32),
        gen_idx=0,
    )
    np.testing.assert_allclose(virtual_result.raw_ramp_vio, 0.0)
    np.testing.assert_allclose(virtual_result.raw_ramp_margin, 0.0)

    network = BlockNetworkSimple.create(
        substation_cap=10.0,
        substation_cap_reverse=5.0,
    )
    network_state = make_state(num_devices=2).replace(
        overflow_penalty_coeff=2.0
    )
    network_result = network.step(
        network_state,
        jnp.asarray([6.0, 7.0], dtype=jnp.float32),
    )
    old_network_violation = jax.nn.relu(13.0 - 10.0) + jax.nn.relu(-13.0 - 5.0)
    np.testing.assert_allclose(
        network_result.raw_substation_power_vio,
        old_network_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(network_result.raw_substation_power_margin),
        old_network_violation,
    )
    np.testing.assert_allclose(
        jax.nn.relu(network_result.normalised_substation_power_margin),
        network_result.normalised_substation_power_vio,
    )
    np.testing.assert_allclose(network_result.reward, -6.0)


def test_combined_margin_preserves_simultaneous_violation_magnitude():
    margin, violation = _combine_two_sided_margins(
        jnp.asarray(0.1, dtype=jnp.float32),
        jnp.asarray(0.2, dtype=jnp.float32),
    )

    np.testing.assert_allclose(violation, 0.3)
    np.testing.assert_allclose(margin, 0.3)
    np.testing.assert_allclose(jax.nn.relu(margin), violation)
