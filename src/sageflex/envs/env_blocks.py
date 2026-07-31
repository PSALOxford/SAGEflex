from flax import struct
import jax.numpy as jnp
import chex
import jax
from pathlib import Path
from importlib.resources import files
from typing import Any, Mapping, Self

from ..jaxmarl_util.spaces import Box, Discrete
from ..networks.Network_3ph_pf_jax import Network_3ph_jax
from ..networks.transmission_nr_sparse import (
    TransmissionNRSparse,
    _resolve_case_bus_idx,
    make_pv_connection_case,
)
from .types import EnvState

# =============================================================================
# Helper Struct for Clean Interface
# =============================================================================


@struct.dataclass
class BlockStepResult:
    """Standardized output from any agent's step function."""
    next_phys_state: tuple[chex.Array, chex.Array, chex.Array] | chex.Array  # The new physical state value (e.g. SoC or Gen_P)
    reward: chex.Array               # The calculated local reward
    net_load_contrib: chex.Numeric = 0.0      # The power contribution to net load (+Cons, -Gen)
    actual_power: chex.Numeric = 0.0
    # Raw Violations (physical units) and Normalised Violations (dimensionless, ∈ [0,1])
    raw_cost: chex.Numeric = 0.0
    raw_soc_vio: chex.Numeric = 0.0               # Step SoC violation (physical: kWh)
    raw_end_soc_vio: chex.Numeric = 0.0           # End-of-episode SoC violation (physical: kWh)
    raw_voltage_vio: chex.Numeric = 0.0               # Network voltage violation (physical: pu)
    raw_substation_power_vio: chex.Numeric = 0.0      # Substation capacity violation (physical: kW)
    raw_temp_vio: chex.Numeric = 0.0                  # Heat-pump comfort violation (physical: degC)
    raw_end_temp_vio: chex.Numeric = 0.0          # Heat-pump terminal comfort violation (physical: degC)
    raw_ramp_vio: chex.Numeric = 0.0              # Generator ramp-tracking violation (physical: kW)
    # Signed physical margins use one convention: positive means violated.
    raw_soc_margin: chex.Numeric = 0.0
    raw_end_soc_margin: chex.Numeric = 0.0
    raw_temp_margin: chex.Numeric = 0.0
    raw_end_temp_margin: chex.Numeric = 0.0
    raw_ramp_margin: chex.Numeric = 0.0
    raw_voltage_margin: chex.Numeric = 0.0
    raw_substation_power_margin: chex.Numeric = 0.0
    normalised_soc_vio: chex.Numeric = 0.0        # Step SoC violation (normalised)
    normalised_end_soc_vio: chex.Numeric = 0.0    # End-of-episode SoC violation (normalised)
    normalised_voltage_vio: chex.Numeric = 0.0        # Network voltage violation (normalised)
    normalised_substation_power_vio: chex.Numeric = 0.0  # Substation capacity violation (normalised)
    normalised_temp_vio: chex.Numeric = 0.0       # Heat-pump comfort violation (normalised)
    normalised_end_temp_vio: chex.Numeric = 0.0   # Heat-pump terminal comfort violation (normalised)
    normalised_ramp_vio: chex.Numeric = 0.0       # Generator ramp-tracking violation (normalised)
    normalised_soc_margin: chex.Numeric = 0.0
    normalised_end_soc_margin: chex.Numeric = 0.0
    normalised_temp_margin: chex.Numeric = 0.0
    normalised_end_temp_margin: chex.Numeric = 0.0
    normalised_ramp_margin: chex.Numeric = 0.0
    normalised_voltage_margin: chex.Numeric = 0.0
    normalised_substation_power_margin: chex.Numeric = 0.0
    slack_p_kw: chex.Numeric = 0.0


def _combine_two_sided_margins(
    first_margin: chex.Array,
    second_margin: chex.Array,
) -> tuple[chex.Array, chex.Array]:
    """Combine lower/upper margins while preserving their summed violation."""
    violation = jax.nn.relu(first_margin) + jax.nn.relu(second_margin)
    margin = jnp.where(
        violation > 0.0,
        violation,
        jnp.maximum(first_margin, second_margin),
    )
    return margin, violation


class BlockNonControllableDemand:
    """Stateless demand block with positive net-load convention."""

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> Self:
        """Build the stateless demand block through the common device hook."""
        del config, dt, episode_length, capacity_scaler, default_action_type
        return cls()

    @staticmethod
    def metadata_values() -> tuple[float, float, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return 0.0, 0.0, 0.0, 1.0

    @staticmethod
    def step_batch(
        blocks: tuple["BlockNonControllableDemand", ...],
        global_state: EnvState,
        device_indices: chex.Array,
    ) -> jnp.ndarray:
        """Gather positive demand contributions as float32 with shape ``(N,)``."""
        del blocks
        indices = jnp.asarray(device_indices, dtype=jnp.int32).reshape(-1)
        return jnp.asarray(global_state.demand[indices], dtype=jnp.float32)


class BlockNonControllableSolar:
    """Stateless solar block with negative net-load convention."""

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> Self:
        """Build the stateless solar block through the common device hook."""
        del config, dt, episode_length, capacity_scaler, default_action_type
        return cls()

    @staticmethod
    def metadata_values() -> tuple[float, float, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return 0.0, 0.0, 0.0, 1.0

    @staticmethod
    def step_batch(
        blocks: tuple["BlockNonControllableSolar", ...],
        global_state: EnvState,
        device_indices: chex.Array,
    ) -> jnp.ndarray:
        """Gather negative solar contributions as float32 with shape ``(N,)``."""
        del blocks
        indices = jnp.asarray(device_indices, dtype=jnp.int32).reshape(-1)
        return -jnp.asarray(global_state.solar[indices], dtype=jnp.float32)


# =============================================================================
# Battery Block
# =============================================================================
def interpretable_efficiency_curve(x: chex.Array, eta_1: float, eta_0: float, k: float) -> chex.Array:
    """
    Args:
        x: normalized power in [-1, 1]
        eta_1: actual efficiency at full load (absolute x equals 1)
        eta_0: actual efficiency close to zero power (absolute x approaches 0)
        k: decay-shape parameter; larger k keeps efficiency high over a wider range

    Returns:
        Efficiency curve
    """
    # Use the absolute value so the curve is symmetric for charge and discharge.
    x_abs = jnp.abs(x)

    # Apply the closed-form curve so x=1 maps to eta_1 and x=0 maps to eta_0.
    numerator = 1 - jnp.exp(-k * x_abs)
    denominator = 1 - jnp.exp(-k)

    eta = eta_0 + (eta_1 - eta_0) * (numerator / denominator)
    return jnp.clip(eta, 0, 100) / 100  # Clip to [0, 1]


@struct.dataclass
class BlockBattery:
    """
    Represents A SINGLE HEMS agent (Battery Storage).
    """

    # --- Physical Parameters (Arrays allow for M batteries per agent if needed) ---
    battery_capacity: chex.Array
    max_power: chex.Array
    end_soc_target: chex.Array
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    deg_cost_coeff: float = 0.005 # degradation cost proportional to energy throughput (based on OPLEM)
    soc_t_penalty_coeff: float = 0.01
    soc_end_penalty_coeff: float = 0.5

    # --- Nonlinear Efficiency Mode ---
    nonlinear_eff_mode: bool = struct.field(pytree_node=False, default=False)
    eta_1_chg: float = 90.0
    eta_0_chg: float = 30.0
    k_chg: float = 5.0
    eta_1_dis: float = 90.0
    eta_0_dis: float = 40.0
    k_dis: float = 5.0

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: float = struct.field(pytree_node=False, default=48.0)
    action_dim: int = struct.field(pytree_node=False, default=1)
    action_nbins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    sim_real: str = struct.field(pytree_node=False, default="real")

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> Self:
        """Build one battery while applying the global power scaler once."""
        capacity_unscaled = float(config.get("capacity", 10.0))
        capacity = capacity_unscaled * capacity_scaler
        max_power = float(
            config.get("max_power", 0.5 * capacity_unscaled)
        ) * capacity_scaler
        end_soc_target = float(
            config.get("end_soc_target", 0.5 * capacity_unscaled)
        ) * capacity_scaler

        return cls(
            battery_capacity=jnp.asarray(capacity, dtype=jnp.float32),
            max_power=jnp.asarray(max_power, dtype=jnp.float32),
            end_soc_target=jnp.asarray(end_soc_target, dtype=jnp.float32),
            charge_eff=float(config.get("charge_eff", 0.95)),
            discharge_eff=float(config.get("discharge_eff", 0.95)),
            deg_cost_coeff=float(config.get("deg_cost_coeff", 0.005)),
            soc_t_penalty_coeff=float(config.get("soc_t_penalty_coeff", 0.01)),
            soc_end_penalty_coeff=float(
                config.get("soc_end_penalty_coeff", 0.5)
            ),
            nonlinear_eff_mode=bool(
                config.get("nonlinear_eff_mode", False)
            ),
            eta_1_chg=float(config.get("eta_1_chg", 90.0)),
            eta_0_chg=float(config.get("eta_0_chg", 30.0)),
            k_chg=float(config.get("k_chg", 5.0)),
            eta_1_dis=float(config.get("eta_1_dis", 90.0)),
            eta_0_dis=float(config.get("eta_0_dis", 40.0)),
            k_dis=float(config.get("k_dis", 5.0)),
            dt=float(dt),
            episode_length=float(episode_length),
            action_dim=int(config.get("action_dim", 1)),
            action_nbins=int(config.get("action_nbins", 5)),
            action_type=str(config.get("action_type", default_action_type)),
            sim_real=str(config.get("sim_real", "real")),
        )

    def initial_state_bounds(
        self,
    ) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Return float32 scalar initial, bounds, and perturbation scale."""
        initial = jnp.asarray(self.end_soc_target, dtype=jnp.float32)
        lower = jnp.asarray(0.0, dtype=jnp.float32)
        upper = jnp.asarray(self.battery_capacity, dtype=jnp.float32)
        perturb_scale = jnp.asarray(0.5, dtype=jnp.float32)
        return initial, lower, upper, perturb_scale

    def observe(
        self,
        global_state: EnvState,
        device_idx: int,
        remaining_steps: chex.Numeric,
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized resource and terminal urgency."""
        soc = jnp.asarray(global_state.soc[device_idx], dtype=jnp.float32)
        capacity = jnp.asarray(self.battery_capacity, dtype=jnp.float32)
        target = jnp.asarray(self.end_soc_target, dtype=jnp.float32)
        remaining = jnp.asarray(remaining_steps, dtype=jnp.float32)
        resource = soc / (capacity + 1e-5)
        urgency = (target - soc) / remaining / ((capacity + 1e-5) / 2.0)
        return resource.astype(jnp.float32), urgency.astype(jnp.float32)

    def metadata_values(
        self,
    ) -> tuple[chex.Array, chex.Array, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.max_power, self.battery_capacity, 0.0, 1.0

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.action_nbins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(f"Unsupported battery action_type={self.action_type!r}.")

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            control_signal = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            act_float = raw_action.astype(jnp.float32)
            control_signal = (act_float / (self.action_nbins - 1)) * 2.0 - 1.0
            control_signal = jnp.clip(control_signal, -1.0, 1.0)
        else:
            raise ValueError(
                f"Unsupported battery action_type={self.action_type!r}."
            )
        return control_signal * self.max_power

    def step(
        self,
        global_state: EnvState,
        global_action: jnp.ndarray,
        bat_idx: int,
    ) -> BlockStepResult:
        """
        All-in-one step function.
        Physics -> NetLoad -> Economy -> Penalty -> Result
        """
        # 1. Physics: Calculate Next SoC
        soc = global_state.soc[bat_idx]
        action = global_action[bat_idx]

        done = global_state.t >= self.episode_length - 1

        target_power = self.decode_action(action)

        if self.nonlinear_eff_mode:
            x_normalized = target_power / self.max_power
            chg_eff = interpretable_efficiency_curve(x_normalized, self.eta_1_chg, self.eta_0_chg, self.k_chg)
            dis_eff = interpretable_efficiency_curve(x_normalized, self.eta_1_dis, self.eta_0_dis, self.k_dis)
            eff = jnp.where(target_power >= 0, chg_eff, 1.0 / dis_eff)
        else:
            eff = jnp.where(target_power >= 0, self.charge_eff, 1.0 / self.discharge_eff)
        energy_delta = target_power * eff * self.dt

        new_soc_unclipped = soc + energy_delta

        if self.sim_real == "real":
            new_soc = jnp.clip(new_soc_unclipped, 0.0, self.battery_capacity)
        else:
            # Differentiable Environment Mode (Soft-Clipping by Next Layer, here we just pass through)
            # Actually, standard practice for gradients is to allow 'virtual' state to go out of bounds
            # and penalize it heavily in the loss.
            new_soc = new_soc_unclipped

        # Back-calculate actual power (Consumption > 0)
        actual_power = (new_soc - soc) / self.dt / eff

        # Battery charging is positive net load; discharging is negative.
        net_load_local = actual_power.sum()

        # 3. Reward Calculation
        # 3.1 Local Device Cost
        # Grid import/export is accounted for once at the logical-agent meter in DistNetEnv.
        deg_cost = jnp.abs(actual_power) * self.deg_cost_coeff * self.dt

        # 3.2 Step Penalty (Constraints)
        upper_margin = new_soc_unclipped - self.battery_capacity
        lower_margin = -new_soc_unclipped
        soc_margin, raw_soc_vio = _combine_two_sided_margins(
            upper_margin,
            lower_margin,
        )

        step_penalty = jnp.sum(raw_soc_vio) * self.soc_t_penalty_coeff

        # 3.3 End of Episode Penalty
        # Penalize if final SoC is lower than initial SoC
        # Only applied if done=True
        end_soc_margin = (self.end_soc_target - new_soc) * done
        end_diff = jax.nn.relu(end_soc_margin)

        # raw_end_soc_vio for Lagrangian (only at last step)
        raw_end_soc_vio = end_diff

        end_penalty = end_diff * self.soc_end_penalty_coeff * done

        total_reward = (-deg_cost - step_penalty - end_penalty).sum().astype(jnp.float32)

        phys_soc_vio = raw_soc_vio.mean().astype(jnp.float32)
        phys_end_soc_vio = raw_end_soc_vio.mean().astype(jnp.float32)
        # normalise these violation so that 1 represents a 100% violation
        norm_soc_vio = (raw_soc_vio / self.max_power / self.episode_length).mean().astype(jnp.float32)
        norm_end_soc_vio = (raw_end_soc_vio / self.end_soc_target).mean().astype(jnp.float32)
        phys_soc_margin = soc_margin.mean().astype(jnp.float32)
        phys_end_soc_margin = end_soc_margin.mean().astype(jnp.float32)
        norm_soc_margin = (
            soc_margin / self.max_power / self.episode_length
        ).mean().astype(jnp.float32)
        norm_end_soc_margin = (
            end_soc_margin / self.end_soc_target
        ).mean().astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=new_soc.squeeze(),
            reward=total_reward,
            net_load_contrib=net_load_local,
            actual_power=actual_power,
            raw_cost=deg_cost.astype(jnp.float32),
            raw_soc_vio=phys_soc_vio,
            raw_end_soc_vio=phys_end_soc_vio,
            raw_voltage_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_soc_margin=phys_soc_margin,
            raw_end_soc_margin=phys_end_soc_margin,
            normalised_soc_vio=norm_soc_vio,
            normalised_end_soc_vio=norm_end_soc_vio,
            normalised_voltage_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_soc_margin=norm_soc_margin,
            normalised_end_soc_margin=norm_end_soc_margin,
        )


# =============================================================================
# Generator Block
# =============================================================================

@struct.dataclass
class BlockGen:
    """
    Represents a Dispatchable Generator (Diesel, Gas, etc.).
    state_phys_val for this agent matches 'gen_p_prev'.
    """

    # --- Physical Parameters ---
    p_min: chex.Array
    p_max: chex.Array
    ramp_up: chex.Array
    ramp_down: chex.Array

    # Economics
    cost_coeff_linear: float = 0.0916 # set to the mean value of the Agile export price to make the results more interesting; otherwise the generator just always generating power
    # TODO: check the impact of this coeff
    cost_coeff_quad: float = 0.01
    ramp_penalty_coeff: float = 5.0

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: float = struct.field(pytree_node=False, default=48.0)
    action_dim: int = struct.field(pytree_node=False, default=1)
    action_nbins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    sim_real: str = struct.field(pytree_node=False, default="real")

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> Self:
        """Build one dispatchable generator from its explicit config."""
        p_min = float(config.get("p_min", 0.0)) * capacity_scaler
        p_max = float(config.get("p_max", 10.0)) * capacity_scaler
        return cls(
            p_min=jnp.asarray(p_min, dtype=jnp.float32),
            p_max=jnp.asarray(p_max, dtype=jnp.float32),
            ramp_up=jnp.asarray(
                config.get("ramp_up", 1.0), dtype=jnp.float32
            ),
            ramp_down=jnp.asarray(
                config.get("ramp_down", 1.0), dtype=jnp.float32
            ),
            cost_coeff_linear=float(
                config.get("cost_coeff_linear", 0.0916)
            ),
            cost_coeff_quad=float(config.get("cost_coeff_quad", 0.01)),
            ramp_penalty_coeff=float(
                config.get("ramp_penalty_coeff", 1.0)
            ),
            dt=float(dt),
            episode_length=float(episode_length),
            action_dim=int(config.get("action_dim", 1)),
            action_nbins=int(config.get("action_nbins", 5)),
            action_type=str(config.get("action_type", default_action_type)),
            sim_real=str(config.get("sim_real", "real")),
        )

    def initial_state_bounds(
        self,
    ) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Return float32 scalar initial, bounds, and perturbation scale."""
        lower = jnp.asarray(self.p_min, dtype=jnp.float32)
        upper = jnp.asarray(self.p_max, dtype=jnp.float32)
        perturb_scale = jnp.asarray(1.0, dtype=jnp.float32)
        return lower, lower, upper, perturb_scale

    def observe(
        self,
        global_state: EnvState,
        device_idx: int,
        remaining_steps: chex.Numeric,
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized output and zero urgency."""
        del remaining_steps
        current_power = jnp.asarray(
            global_state.gen_p_prev[device_idx],
            dtype=jnp.float32,
        )
        p_max = jnp.asarray(self.p_max, dtype=jnp.float32)
        resource = current_power / (p_max + 1e-5)
        urgency = jnp.asarray(0.0, dtype=jnp.float32)
        return resource.astype(jnp.float32), urgency

    def metadata_values(
        self,
    ) -> tuple[chex.Array, chex.Array, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.p_max, self.p_max, 0.0, 1.0

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.action_nbins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(
            f"Unsupported generator action_type={self.action_type!r}."
        )

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (
                raw_action.astype(jnp.float32) / (self.action_nbins - 1)
            ) * 2.0 - 1.0
        else:
            raise ValueError(
                f"Unsupported generator action_type={self.action_type!r}."
            )

        sig_01 = (sig + 1.0) / 2.0
        target_p = self.p_min + sig_01 * (self.p_max - self.p_min)
        return target_p

    def step(self,
            global_state: EnvState,
            global_action: jnp.ndarray,
            gen_idx: int
            ) -> BlockStepResult:

        # 1. Physics: Calculate Next Power
        current_power = global_state.gen_p_prev[gen_idx]
        action = global_action[gen_idx]

        target_p = self.decode_action(action)

        delta_req = target_p - current_power

        if self.sim_real == "real":
            delta_clipped = jnp.clip(delta_req, -self.ramp_down * self.p_max * self.dt, self.ramp_up * self.p_max * self.dt)
            next_p_phys = current_power + delta_clipped
            next_p = jnp.clip(next_p_phys, self.p_min, self.p_max)
        else:
            next_p = target_p

        # 2. Net Load Calculation (Generator reduces load)
        actual_power_gen = next_p
        # Generator output reduces net load.
        net_load_local = -actual_power_gen.sum()

        # 3. Reward Calculation
        # 3.1 Fuel Cost
        # Grid import/export is accounted for once at the logical-agent meter in DistNetEnv.
        fuel_cost = (self.cost_coeff_linear * actual_power_gen + \
                     self.cost_coeff_quad / self.p_max * (actual_power_gen**2)) * self.dt
        # jax.debug.print("{}, {}, {}", self.cost_coeff_linear, self.cost_coeff_quad, fuel_cost)

        # Positive margin means the requested change exceeds either ramp limit.
        if self.sim_real == "real":
            ramp_margin, violation = _combine_two_sided_margins(
                delta_req - self.ramp_up * self.p_max * self.dt,
                -delta_req - self.ramp_down * self.p_max * self.dt,
            )
        else:
            # Virtual dynamics intentionally disable the physical ramp constraint.
            ramp_margin = jnp.zeros_like(delta_req, dtype=jnp.float32)
            violation = jnp.zeros_like(delta_req, dtype=jnp.float32)
        ramp_pen = violation * self.ramp_penalty_coeff

        total_reward = (-fuel_cost - ramp_pen).sum().astype(jnp.float32)

        phys_ramp_vio = violation.mean().astype(jnp.float32)
        # normalise these violation so that 1 represents a 100% violation
        norm_ramp_vio = (violation / ((self.ramp_up + self.ramp_down) / 2 * self.p_max * self.episode_length)).mean().astype(jnp.float32)
        phys_ramp_margin = ramp_margin.mean().astype(jnp.float32)
        norm_ramp_margin = (
            ramp_margin
            / ((self.ramp_up + self.ramp_down) / 2 * self.p_max * self.episode_length)
        ).mean().astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=next_p.squeeze(),
            reward=total_reward,
            net_load_contrib=net_load_local,
            actual_power=actual_power_gen,
            raw_cost=jnp.sum(fuel_cost).astype(jnp.float32),
            raw_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_voltage_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_ramp_vio=phys_ramp_vio,
            raw_ramp_margin=phys_ramp_margin,
            normalised_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_voltage_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_ramp_vio=norm_ramp_vio,
            normalised_ramp_margin=norm_ramp_margin,
        )



@struct.dataclass
class BlockHeatPump:
    """
    First-order discrete RC model for single-zone thermal dynamics.
    state_phys_val for this agent matches indoor temperature.
    """

    # --- Thermal Parameters (defaults from the provided table) ---
    c_th: float = 2.0       # [kWh/degC], reference value at p_rated_ref
    r_th: float = 2.0       # [degC/kW], reference value at p_rated_ref
    p_rated: float = 5.6    # [kW] electrical rated power
    p_rated_ref: float = 5.6  # [kW] reference power where c_th/r_th are defined
    cop: float = 2.25       # [-]
    theta_r: float = 20   # [degC] comfort setpoint
    end_temp_target: float = 20 # [degC] end of episode comfort target
    deadband: float = 1   # [degC]
    deg_cost_coeff: float = 0.005 # degradation cost proportional to energy throughput (based on OPLEM)

    # --- Penalty ---
    comfort_penalty_coeff: float = 1.0
    comfort_end_penalty_coeff: float = 1.0

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: float = struct.field(pytree_node=False, default=48.0)
    action_dim: int = struct.field(pytree_node=False, default=1)
    action_nbins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    sim_real: str = struct.field(pytree_node=False, default="real")

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> Self:
        """Build one heat pump and scale only its electrical power rating."""
        obsolete_penalty_keys = {
            "comfort_penalty_coeff",
            "comfort_end_penalty_coeff",
        } & set(config)
        if obsolete_penalty_keys:
            raise ValueError(
                "Heat-pump config uses obsolete penalty keys "
                f"{sorted(obsolete_penalty_keys)}; use temp_t_penalty_coeff and "
                "temp_end_penalty_coeff."
            )
        p_rated = float(config.get("p_rated", 5.6)) * capacity_scaler
        theta_r = float(config.get("theta_r", 20.0))
        deadband = max(float(config.get("deadband", 1.0)), 1e-3)
        temp_penalty = float(config.get("temp_t_penalty_coeff", 1.0))
        end_temp_penalty = max(
            float(config.get("temp_end_penalty_coeff", temp_penalty)),
            temp_penalty,
        )
        return cls(
            c_th=float(config.get("c_th", 2.0)),
            r_th=float(config.get("r_th", 2.0)),
            p_rated=p_rated,
            p_rated_ref=float(config.get("p_rated_ref", 5.6)),
            cop=float(config.get("cop", 2.25)),
            theta_r=theta_r,
            end_temp_target=float(
                config.get("end_temp_target", theta_r)
            ),
            deadband=deadband,
            deg_cost_coeff=float(config.get("deg_cost_coeff", 0.005)),
            comfort_penalty_coeff=temp_penalty,
            comfort_end_penalty_coeff=end_temp_penalty,
            dt=float(dt),
            episode_length=float(episode_length),
            action_dim=int(config.get("action_dim", 1)),
            action_nbins=int(config.get("action_nbins", 5)),
            action_type=str(config.get("action_type", default_action_type)),
            sim_real=str(config.get("sim_real", "real")),
        )

    def initial_state_bounds(
        self,
    ) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Return float32 scalar initial, bounds, and perturbation scale."""
        setpoint = jnp.asarray(self.theta_r, dtype=jnp.float32)
        deadband = jnp.asarray(self.deadband, dtype=jnp.float32)
        perturb_scale = jnp.asarray(0.5, dtype=jnp.float32)
        return (
            setpoint,
            setpoint - deadband,
            setpoint + deadband,
            perturb_scale,
        )

    def observe(
        self,
        global_state: EnvState,
        device_idx: int,
        remaining_steps: chex.Numeric,
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized temperature and terminal urgency."""
        indoor_temp = jnp.asarray(
            global_state.indoor_temp[device_idx],
            dtype=jnp.float32,
        )
        setpoint = jnp.asarray(self.theta_r, dtype=jnp.float32)
        deadband = jnp.asarray(self.deadband, dtype=jnp.float32)
        target = jnp.asarray(self.end_temp_target, dtype=jnp.float32)
        remaining = jnp.asarray(remaining_steps, dtype=jnp.float32)
        denominator = deadband + 1e-5
        resource = (indoor_temp - setpoint) / denominator
        urgency = (target - indoor_temp) / remaining / denominator
        return resource.astype(jnp.float32), urgency.astype(jnp.float32)

    def metadata_values(
        self,
    ) -> tuple[float, float, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.p_rated, self.p_rated, self.theta_r, self.deadband

    def _scaled_rc(self):
        """
        Auto-scale R/C with rated power so normalized thermal dynamics are preserved:
          - C_eff = C_ref * (P_rated / P_ref)
          - R_eff = R_ref / (P_rated / P_ref)
        This keeps:
          - time constant tau = R*C unchanged
          - heating gain from duty action unchanged
        """
        p_ref = jnp.maximum(jnp.asarray(self.p_rated_ref, dtype=jnp.float32), 1e-6)
        p_rat = jnp.maximum(jnp.asarray(self.p_rated, dtype=jnp.float32), 1e-6)
        scale = p_rat / p_ref
        c_eff = jnp.asarray(self.c_th, dtype=jnp.float32) * scale
        r_eff = jnp.asarray(self.r_th, dtype=jnp.float32) / scale
        return r_eff, c_eff

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.action_nbins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(
            f"Unsupported heat-pump action_type={self.action_type!r}."
        )

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        """
        Maps raw action to electrical heat-pump power in [0, p_rated].
        Continuous: raw in [-1, 1] -> duty in [0, 1]
        Discrete:   bin in {0 ... action_nbins-1} -> duty in [0, 1]
        """
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (
                raw_action.astype(jnp.float32) / (self.action_nbins - 1)
            ) * 2.0 - 1.0
            sig = jnp.clip(sig, -1.0, 1.0)
        else:
            raise ValueError(
                f"Unsupported heat-pump action_type={self.action_type!r}."
            )

        duty = (sig + 1.0) / 2.0
        return jnp.clip(duty, 0.0, 1.0) * self.p_rated

    def step_temperature(
        self,
        indoor_temp: chex.Array,
        raw_action: chex.Array,
        outdoor_temp: chex.Array,
        comfort_penalty_coeff: chex.Numeric | None = None,
        comfort_end_penalty_coeff: chex.Numeric | None = None,
        done: chex.Numeric = 0.0,
    ) -> BlockStepResult:
        """
        One-step thermal update with the discrete RC model:

        ``T[k+1] = T[k] + dt/C * ((T_out[k]-T[k])/R + COP * P_hp[k])``
        """
        indoor_temp = jnp.asarray(indoor_temp, dtype=jnp.float32)
        outdoor_temp = jnp.asarray(outdoor_temp, dtype=jnp.float32)

        power_cmd = self.decode_action(raw_action)
        power_cmd = jnp.asarray(power_cmd, dtype=jnp.float32).sum()
        r_eff, c_eff = self._scaled_rc()
        if comfort_penalty_coeff is None:
            comfort_penalty_coeff = self.comfort_penalty_coeff
        if comfort_end_penalty_coeff is None:
            comfort_end_penalty_coeff = comfort_penalty_coeff
        comfort_end_penalty_coeff = jnp.maximum(comfort_end_penalty_coeff, comfort_penalty_coeff)
        done = jnp.asarray(done, dtype=jnp.float32)

        heat_gain = self.cop * power_cmd
        temp_delta = (self.dt / c_eff) * ((outdoor_temp - indoor_temp) / r_eff + heat_gain)
        next_temp_unclipped = indoor_temp + temp_delta # saved for violation signal for learning

        comfort_lo = self.theta_r - self.deadband
        comfort_hi = self.theta_r + self.deadband
        if self.sim_real == "real":
            next_temp = jnp.clip(next_temp_unclipped, comfort_lo, comfort_hi)
        else:
            next_temp = next_temp_unclipped

        # Back-calculate realized HP power from the clipped temperature transition,
        # matching the battery block's "state clip -> actual power" pattern.
        cop_safe = jnp.maximum(jnp.asarray(self.cop, dtype=jnp.float32), 1e-6)
        temp_delta_real = next_temp - indoor_temp
        actual_power = (
            (temp_delta_real * c_eff / self.dt) - ((outdoor_temp - indoor_temp) / r_eff)
        ) / cop_safe

        net_load_local = actual_power
        # Grid import/export is accounted for once at the logical-agent meter in DistNetEnv.
        # Keep only the local heat-pump degradation term here.
        deg_cost = jnp.abs(actual_power) * self.deg_cost_coeff * self.dt

        # Keep violation logic on unclipped dynamics for optimization signal.
        comfort_margin, comfort_vio = _combine_two_sided_margins(
            comfort_lo - next_temp_unclipped,
            next_temp_unclipped - comfort_hi,
        )
        comfort_penalty = comfort_vio * comfort_penalty_coeff
        end_temp_margin = (self.end_temp_target - next_temp) * done
        end_comfort_vio = jax.nn.relu(end_temp_margin)
        end_comfort_penalty = end_comfort_vio * comfort_end_penalty_coeff

        reward = (-deg_cost - comfort_penalty - end_comfort_penalty).astype(jnp.float32)

        phys_temp_vio = comfort_vio.astype(jnp.float32)
        phys_end_temp_vio = end_comfort_vio.astype(jnp.float32)
        # normalise these violation so that 1 represents a 100% violation
        norm_temp_vio = (comfort_vio / self.deadband / self.episode_length).astype(jnp.float32)
        norm_end_temp_vio = (end_comfort_vio / self.deadband).astype(jnp.float32)
        raw_temp_margin = comfort_margin.astype(jnp.float32)
        raw_end_temp_margin = end_temp_margin.astype(jnp.float32)
        normalised_temp_margin = (
            comfort_margin / self.deadband / self.episode_length
        ).astype(jnp.float32)
        normalised_end_temp_margin = (
            end_temp_margin / self.deadband
        ).astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=next_temp.squeeze(),
            reward=reward.squeeze(),
            net_load_contrib=net_load_local.astype(jnp.float32),
            actual_power=actual_power.astype(jnp.float32),
            raw_cost=deg_cost.astype(jnp.float32),
            raw_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_voltage_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_temp_vio=phys_temp_vio,
            raw_end_temp_vio=phys_end_temp_vio,
            raw_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_temp_margin=raw_temp_margin,
            raw_end_temp_margin=raw_end_temp_margin,
            normalised_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_voltage_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_temp_vio=norm_temp_vio,
            normalised_end_temp_vio=norm_end_temp_vio,
            normalised_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_temp_margin=normalised_temp_margin,
            normalised_end_temp_margin=normalised_end_temp_margin,
        )

    def step(
        self,
        global_state: EnvState,
        global_action: jnp.ndarray,
        hp_idx: int,
    ) -> BlockStepResult:
        """
        Global-state wrapper for coordinator environments.

        Household demand, solar, and tariff accounting belong to their own
        blocks and the logical-agent meter.
        """
        action = global_action[hp_idx]
        indoor_temp = global_state.indoor_temp[hp_idx]
        outdoor_temp = global_state.outdoor_temp[hp_idx]
        done = global_state.t >= self.episode_length - 1

        return self.step_temperature(
            indoor_temp=indoor_temp,
            raw_action=action,
            outdoor_temp=outdoor_temp,
            comfort_penalty_coeff=self.comfort_penalty_coeff,
            comfort_end_penalty_coeff=self.comfort_end_penalty_coeff,
            done=done,
        )


def load_oxford_outdoor_temperature(
    csv_path: str | None = None,
    date: str | None = None,
    time_col: str = "local_time",
    temp_col: str = "t2m",
) -> chex.Array:
    """
    Load Oxford outdoor temperature profile from Renewables.ninja CSV.
    If `date` is provided (e.g. '2019-12-15'), returns only that day.
    """
    import pandas as pd

    if csv_path is None:
        csv_path = Path(files("sageflex.data")) / "envs" / "ninja_temp_oxford_2019_raw.csv"
    assert isinstance(csv_path, Path)

    df = pd.read_csv(csv_path, comment="#")
    df[time_col] = pd.to_datetime(df[time_col])
    if date is not None:
        day = pd.Timestamp(date).date()
        df = df[df[time_col].dt.date == day]

    return jnp.asarray(df[temp_col].to_numpy(dtype="float32"))


@struct.dataclass
class BlockNetwork:
    """
    Represents the Distribution Network Environment.
    Handles topology, power flow physics, and grid safety constraints.
    """

    # --- Static Config (Metadata) ---
    network_name: str = struct.field(pytree_node=False, default='ieee13')

    v_min: float = struct.field(pytree_node=False, default=0.95)
    v_max: float = struct.field(pytree_node=False, default=1.05)
    line_amp_limit: float = struct.field(pytree_node=False, default=300.0)
    episode_length: float = struct.field(pytree_node=False, default=48.0)

    # --- Internal Physics Model ---
    pf_model: object = struct.field(pytree_node=False, default=None)

    # Base Loads (Static background loads)
    base_sl: chex.Array | None = None
    base_sw: chex.Array | None = None
    base_sd: chex.Array | None = None
    v_slack: float = 1.0

    # Topology Indices
    agent_net_indices: chex.Array | list[int | None] | None = None
    agent_is_wye: chex.Array | None = None
    agent_is_del: chex.Array | None = None
    agent_connection_type: chex.Array | None = None
    agent_voltage_sensitivity: chex.Array | None = None
    non_zero_idx: chex.Array | None = None

    @classmethod
    def create(cls, network_name: str, num_devices: int, seed: int = 42,
               v_min: float = 0.95, v_max: float = 1.05, i_limit: float = 300.0,
               vol_coeff: float = 1e4, cur_coeff: float = 1e3, episode_length: float = 48.0,
               agent_net_indices: list[int | None] | None = None) -> "BlockNetwork":
        """
        Factory method to initialize the network and resolve agent placement.
        Must be called OUTSIDE of jax.jit (on CPU) during env __init__.
        """
        # Use NumPy here because this one-time setup runs outside the JIT path.
        import numpy as onp

        # Build the feeder-specific three-phase power-flow model.
        pf_model = Network_3ph_jax(network_name=network_name)
        # Apply the requested voltage bounds to the network model.
        pf_model.vmin = v_min
        pf_model.vmax = v_max

        # Read the base feeder load tensors from the network data.
        s_loads, s_wye, s_del = pf_model.get_zbus_pf_inps_from_bus_df()

        # Scale down the static background load so flexible devices remain visible in the experiments.
        scale = 0.2
        base_sl = jax.device_put(s_loads * scale)
        base_sw = jax.device_put(s_wye * scale)
        base_sd = jax.device_put(s_del * scale)

        # Find the phase indices that correspond to physically connected phases.
        Y_diag = pf_model.Y.diagonal()
        valid_indices = onp.where(onp.abs(Y_diag) > 1e-5)[0].tolist()
        if network_name == 'ieee123':
            # Restrict placement to phases that also have non-trivial load on the fragile IEEE123 feeder.
            valid_indices = [idx for idx in valid_indices if onp.abs(s_loads[idx]) > 1e-3]

            print(f"Valid bus indices for agent placement: {valid_indices}, which has {len(valid_indices)} in total.")
        # Read the bus connection type table used to derive wye/delta metadata.
        connects = pf_model.bus_df['connect'].values

        # Start from either user-provided placements or an all-random placeholder list.
        if agent_net_indices is None:
            requested_indices = [None] * num_devices
        else:
            # Copy the placement request so we can validate and fill it in place.
            requested_indices = list(agent_net_indices)
            if len(requested_indices) != num_devices:
                raise ValueError(
                    f"agent_net_indices must have length {num_devices}, got {len(requested_indices)}."
                )

        # Use a set for fast membership checks during explicit placement validation.
        valid_index_set = {int(idx) for idx in valid_indices}
        # Store the final resolved phase index for each agent/device.
        chosen_indices: list[int | None] = [None] * num_devices
        # Track only those positions that still need random sampling.
        missing_positions = []
        for agent_idx, net_idx in enumerate(requested_indices):
            # Leave unspecified placements to the random sampler below.
            if net_idx is None:
                missing_positions.append(agent_idx)
                continue
            # Normalize any provided index to a Python int before validation.
            net_idx = int(net_idx)
            if net_idx not in valid_index_set:
                raise ValueError(
                    f"Invalid net_index={net_idx} for agent_{agent_idx} on network {network_name}. " +
                    f"Valid indices are drawn from {valid_indices}."
                )
            # Accept explicit valid placements exactly as provided by the user.
            chosen_indices[agent_idx] = net_idx

        # Use the configured seed so partially random placements are reproducible.
        rng = onp.random.RandomState(seed)
        if missing_positions:
            # Sample with replacement only if the feeder has fewer valid indices than missing agents/devices.
            sample_replace = len(valid_indices) < len(missing_positions)
            sampled_indices = rng.choice(valid_indices, size=len(missing_positions), replace=sample_replace)
            for agent_idx, net_idx in zip(missing_positions, sampled_indices):
                chosen_indices[agent_idx] = int(net_idx)

        # Convert the resolved placements to a dense integer array for JAX.
        chosen_indices: onp.ndarray = onp.asarray(chosen_indices, dtype=onp.int32)
        agent_net_indices = jax.device_put(jnp.array(chosen_indices, dtype=jnp.int32))
        # Build a lookup from flattened phase index to bus connection type.
        conn_dict = {}
        for i in range(1, len(pf_model.bus_df)):
            c = connects[i]
            b = (i-1)*3
            for off in range(3):
                conn_dict[b+off] = c

        # Derive per-agent/device connection flags from the resolved placements.
        is_wye = [conn_dict.get(idx, 'Y') == 'Y' for idx in chosen_indices]
        is_del = [conn_dict.get(idx, 'Y') == 'D' for idx in chosen_indices]

        # Move the connection flags onto the device/JAX side.
        agent_is_wye = jax.device_put(jnp.array(is_wye, dtype=jnp.float32))
        agent_is_del = jax.device_put(jnp.array(is_del, dtype=jnp.float32))

        #####################################################
        ### Extra voltage info
        # Connection Type Feature (1=A-Wye, ..., 6=C-Delta) normalized to 1.0
        # For Phase: A=1, B=2, C=3.
        # is_del adds 3 to shift to 4,5,6
        phase_offsets = onp.array([idx % 3 for idx in chosen_indices]) + 1
        connection_type_raw = phase_offsets + 3 * onp.array(is_del)
        agent_connection_type = jax.device_put(jnp.array(connection_type_raw / 6.0, dtype=jnp.float32))

        # Compute Voltage Sensitivities using the Linear Model
        # Flat start inputs
        # oplem assumes v0 size includes slack bus, so len(bus_df) * 3 is correct.
        # S0 should strictly be pf load phase length so (len(bus_df) - 1) * 3 is correct.
        v0 = jnp.tile(pf_model.vs_pattern_jax, len(pf_model.bus_df))
        S0 = jnp.zeros((len(pf_model.bus_df) - 1) * 3, dtype=jnp.complex128)

        # Convert necessary components to numpy arrays for the underlying linear_model_setup
        v0_np = onp.array(v0)
        S0_np = onp.array(S0)

        # Use underlying oplem network linear model methodology
        pf_model.linear_model_setup(v0_np, S0_np, S0_np)

        # K_wye and K_del are real [N_nodes, N_nodes*2]. The first N_nodes correspond to active power P.
        # We need the sensitivity of node i voltage magnitude to active power P at node i.
        # This is on the diagonal of the first half block of K_wye / K_del.
        k_wye_diag = onp.diag(pf_model.K_wye[:, :pf_model.K_wye.shape[0]])
        k_del_diag = onp.diag(pf_model.K_del[:, :pf_model.K_del.shape[0]])

        agent_sensitivity_raw = onp.where(is_wye, k_wye_diag[chosen_indices], k_del_diag[chosen_indices])
        agent_voltage_sensitivity = jax.device_put(jnp.array(agent_sensitivity_raw, dtype=jnp.float32))
        #####################################################

        non_zero_idx = jnp.where(jnp.abs(jnp.diag(pf_model.Y)) >= 1e-6)[0]

        return cls(
            network_name=network_name,
            v_min=v_min,
            v_max=v_max,
            line_amp_limit=i_limit,
            pf_model=pf_model,
            base_sl=base_sl,
            base_sw=base_sw,
            base_sd=base_sd,
            v_slack=pf_model.Vslack_ph,
            agent_net_indices=agent_net_indices,
            agent_is_wye=agent_is_wye,
            agent_is_del=agent_is_del,
            agent_connection_type=agent_connection_type,
            agent_voltage_sensitivity=agent_voltage_sensitivity,
            non_zero_idx=non_zero_idx
        )

    def step(self, agent_loads: chex.Array, pf_method: str | None = None):
        """
        Runs the Physics Engine.
        Args:
            agent_loads: Complex power (VA) consumption of each connected device. [N_devices]
            pf_method: 'no_grad' (Standard ZBus), 'gmres_solver' (Implicit), 'direct_unfold' (Scan Unroll), or None (Default Imp).
        Returns:
            v_mag: Voltage magnitude vector (all nodes)
            i_mag: Line current magnitude vector
            v_agent: Voltage magnitudes at the selected device locations
        """
        # 1. Update Injections
        S_L = self.base_sl.at[self.agent_net_indices].add(agent_loads).astype(jnp.complex128)
        S_W = self.base_sw.at[self.agent_net_indices].add(agent_loads * self.agent_is_wye).astype(jnp.complex128)
        S_D = self.base_sd.at[self.agent_net_indices].add(agent_loads * self.agent_is_del).astype(jnp.complex128)

        # 2. Call Solver
        if pf_method == 'no_grad':
            # Use Standard Fast Power Flow (No gradients, while_loop)
            (v_flat, _, _, _, S_slack, i_lines, _) = self.pf_model.zbus_pf_jax(S_L, S_W, S_D)
        else:
            # Use Differentiable Power Flow (Implicit or Direct Unfold)
            # method can be passed through pf_method (e.g. 'direct_unfold') or None (use default)
            (v_flat, _, _, _, S_slack, i_lines, _) = self.pf_model.zbus_pf_jax_imp(S_L, S_W, S_D, method=pf_method)

        # 3. Process Results
        v_mag = jnp.abs(v_flat[3:]) / self.v_slack
        #
        i_mag = jnp.abs(i_lines)
        substation_power = jnp.sum(jnp.abs(S_slack))
        slack_p_kw = jnp.sum(jnp.real(S_slack))
        line_loading = jnp.max(i_mag)

        v_agent_local = v_mag[self.agent_net_indices]

        # convert to float32
        v_mag = v_mag.astype(jnp.float32)
        i_mag = i_mag.astype(jnp.float32)
        v_agent_local = v_agent_local.astype(jnp.float32)

        ### calculate safety reward ###
        v_valid = v_mag[self.non_zero_idx]

        v_lower_margin = jnp.max(self.v_min - v_valid)
        v_upper_margin = jnp.max(v_valid - self.v_max)
        voltage_margin, total_v_vio = _combine_two_sided_margins(
            v_lower_margin,
            v_upper_margin,
        )
        # Several buses can violate opposite limits simultaneously. Preserve
        # their established summed magnitude when infeasible and report the
        # worst (negative) slack when every bus is feasible.

        # Voltage costs are exposed as signed constraints. The built-in
        # objective does not apply a second hidden network penalty.
        penalty = jnp.asarray(0.0, dtype=jnp.float32)

        raw_v_vio = total_v_vio.astype(jnp.float32)
        # normalise these violation so that 1 represents a 100% violation
        normalised_v_vio = (total_v_vio / ((self.v_max - self.v_min)/2 * self.episode_length)).astype(jnp.float32)
        normalised_v_margin = (
            voltage_margin / ((self.v_max - self.v_min) / 2 * self.episode_length)
        ).astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=(v_mag, i_mag, v_agent_local),
            reward=-penalty.astype(jnp.float32),
            net_load_contrib=substation_power.astype(jnp.float32),
            actual_power=line_loading.astype(jnp.float32),
            raw_cost=jnp.asarray(0.0, dtype=jnp.float32),
            raw_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_voltage_vio=raw_v_vio,
            raw_voltage_margin=voltage_margin.astype(jnp.float32),
            raw_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_voltage_vio=normalised_v_vio,
            normalised_voltage_margin=normalised_v_margin,
            normalised_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            slack_p_kw=slack_p_kw.astype(jnp.float32),
        )


@struct.dataclass
class BlockTransmissionNetwork:
    """Transmission AC PF block coupled to one distribution feeder.

    The feeder slack real-power import is scaled and applied at one transmission
    bus. The connected bus is treated as PV: P is specified by the feeder, while
    transmission-side Q remains part of the sparse Newton solve.
    """

    case_name: str = struct.field(pytree_node=False, default="case14")
    connection_bus: int = struct.field(pytree_node=False, default=10)
    connection_bus_idx: int = struct.field(pytree_node=False, default=9)
    base_mva: float = struct.field(pytree_node=False, default=100.0)
    fixed_load_mw: float = struct.field(pytree_node=False, default=0.0)
    distribution_power_scale: float = struct.field(pytree_node=False, default=1.0)
    v_min: float = struct.field(pytree_node=False, default=0.94)
    v_max: float = struct.field(pytree_node=False, default=1.06)
    line_mva_limit: float = struct.field(pytree_node=False, default=0.0)
    episode_length: float = struct.field(pytree_node=False, default=48.0)
    solver: object = struct.field(pytree_node=False, default=None)
    branch_from: chex.Array | None = None
    branch_to: chex.Array | None = None
    branch_yff: chex.Array | None = None
    branch_yft: chex.Array | None = None
    branch_ytf: chex.Array | None = None
    branch_ytt: chex.Array | None = None
    p_inj_base: chex.Array | None = None
    q_inj_base: chex.Array | None = None
    pv_idx: chex.Array | None = None
    pq_idx: chex.Array | None = None
    voltage_constraint_idx: chex.Array | None = None

    @classmethod
    def create(
        cls,
        case_name: str = "case14",
        connection_bus: int = 10,
        distribution_base_p_mw: float = 1.0,
        distribution_power_scale: float | None = None,
        v_min: float = 0.94,
        v_max: float = 1.06,
        line_mva_limit: float | None = None,
        episode_length: float = 48.0,
    ) -> "BlockTransmissionNetwork":
        case = make_pv_connection_case(case_name, int(connection_bus))
        connection_bus_id = int(connection_bus)
        connection_bus_idx = _resolve_case_bus_idx(case, connection_bus_id, str(case_name))
        fixed_load_mw = float(case.bus[connection_bus_idx, 2])
        if distribution_power_scale is None:
            if distribution_base_p_mw <= 0:
                raise ValueError("distribution_base_p_mw must be positive for automatic scaling.")
            # Match the feeder baseline import to the fixed load originally at the bus.
            distribution_power_scale = fixed_load_mw / float(distribution_base_p_mw)

        # The sparse NR solver owns the transmission voltage solve; branch
        # admittances are cached below for post-solve line-flow constraints.
        solver = TransmissionNRSparse(
            Ybus=case.ybus,
            P_inj=case.p_inj,
            Q_inj=case.q_inj,
            slack_idx=case.slack_idx,
            pv_idx=case.pv_idx,
            pq_idx=case.pq_idx,
            V_mag_init=case.v_mag_init,
            Theta_init=case.theta_init,
        )
        line_limit = 0.0 if line_mva_limit is None else float(line_mva_limit)
        return cls(
            case_name=str(case_name),
            connection_bus=connection_bus_id,
            connection_bus_idx=connection_bus_idx,
            base_mva=float(case.base_mva),
            fixed_load_mw=fixed_load_mw,
            distribution_power_scale=float(distribution_power_scale),
            v_min=float(v_min),
            v_max=float(v_max),
            line_mva_limit=line_limit,
            episode_length=float(episode_length),
            solver=solver,
            branch_from=jax.device_put(jnp.asarray(case.branch_from, dtype=jnp.int32)),
            branch_to=jax.device_put(jnp.asarray(case.branch_to, dtype=jnp.int32)),
            branch_yff=jax.device_put(jnp.asarray(case.branch_yff, dtype=jnp.complex128)),
            branch_yft=jax.device_put(jnp.asarray(case.branch_yft, dtype=jnp.complex128)),
            branch_ytf=jax.device_put(jnp.asarray(case.branch_ytf, dtype=jnp.complex128)),
            branch_ytt=jax.device_put(jnp.asarray(case.branch_ytt, dtype=jnp.complex128)),
            p_inj_base=jax.device_put(jnp.asarray(case.p_inj, dtype=jnp.float64)),
            q_inj_base=jax.device_put(jnp.asarray(case.q_inj, dtype=jnp.float64)),
            pv_idx=jax.device_put(jnp.asarray(case.pv_idx, dtype=jnp.int32)),
            pq_idx=jax.device_put(jnp.asarray(case.pq_idx, dtype=jnp.int32)),
            voltage_constraint_idx=jax.device_put(jnp.asarray(case.pq_idx, dtype=jnp.int32)),
        )

    def _branch_mva(self, v_mag: chex.Array, theta: chex.Array) -> chex.Array:
        v_complex = v_mag * jnp.exp(1j * theta)
        vf = v_complex[self.branch_from]
        vt = v_complex[self.branch_to]
        i_from = self.branch_yff * vf + self.branch_yft * vt
        i_to = self.branch_ytf * vf + self.branch_ytt * vt
        s_from = self.base_mva * vf * jnp.conj(i_from)
        s_to = self.base_mva * vt * jnp.conj(i_to)
        return jnp.maximum(jnp.abs(s_from), jnp.abs(s_to)).astype(jnp.float32)

    def step(self, distribution_slack_p_kw: chex.Array, num_iterations: int = 10) -> BlockStepResult:
        # Convert feeder slack import from kW to scaled MW before applying it to
        # transmission P injection.
        distribution_p_mw = jnp.asarray(distribution_slack_p_kw, dtype=jnp.float64) / 1000.0
        scaled_distribution_p_mw = distribution_p_mw * self.distribution_power_scale
        p_inj = self.p_inj_base
        # Solver convention is P_inj = generation - load. The feeder replaces
        # the selected fixed load, so first remove that fixed load from the base
        # case, then subtract the dynamic feeder import.
        p_inj = p_inj.at[self.connection_bus_idx].add(self.fixed_load_mw / self.base_mva)
        p_inj = p_inj.at[self.connection_bus_idx].add(-scaled_distribution_p_mw / self.base_mva)

        v_batch, theta_batch, _ = self.solver.solve_batch(
            p_inj[jnp.newaxis, :],
            self.q_inj_base[jnp.newaxis, :],
            num_iterations=int(num_iterations),
            use_vmap=True,
        )
        v_mag = v_batch[0]
        theta = theta_batch[0]
        branch_mva = self._branch_mva(v_mag, theta)
        max_line_mva = jnp.max(branch_mva)

        # PV/slack voltage magnitudes are fixed by transmission setpoints; only
        # PQ buses contribute to the RL-facing voltage safety signal.
        v_constraint = v_mag[self.voltage_constraint_idx]
        lower_voltage_margin = jnp.max(self.v_min - v_constraint)
        upper_voltage_margin = jnp.max(v_constraint - self.v_max)
        voltage_margin, voltage_vio = _combine_two_sided_margins(
            lower_voltage_margin,
            upper_voltage_margin,
        )
        voltage_vio = voltage_vio.astype(jnp.float32)
        # Composite voltage constraints sum simultaneous lower/upper
        # violations, then use the worst negative slack in the feasible set.
        voltage_margin = voltage_margin.astype(jnp.float32)
        voltage_den = jnp.maximum(
            jnp.asarray((self.v_max - self.v_min) / 2.0 * self.episode_length, dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        normalised_voltage_vio = (voltage_vio / voltage_den).astype(jnp.float32)
        normalised_voltage_margin = (
            voltage_margin / voltage_den
        ).astype(jnp.float32)

        if self.line_mva_limit > 0:
            # Lineflow violation is reported in MVA and normalised over one episode.
            line_margin = (max_line_mva - self.line_mva_limit).astype(jnp.float32)
            line_vio = jax.nn.relu(line_margin).astype(jnp.float32)
            normalised_line_vio = (
                line_vio
                / jnp.asarray(self.line_mva_limit * self.episode_length, dtype=jnp.float32)
            ).astype(jnp.float32)
            normalised_line_margin = (
                line_margin
                / jnp.asarray(
                    self.line_mva_limit * self.episode_length,
                    dtype=jnp.float32,
                )
            ).astype(jnp.float32)
        else:
            line_margin = jnp.asarray(0.0, dtype=jnp.float32)
            line_vio = jnp.asarray(0.0, dtype=jnp.float32)
            normalised_line_vio = jnp.asarray(0.0, dtype=jnp.float32)
            normalised_line_margin = jnp.asarray(0.0, dtype=jnp.float32)

        return BlockStepResult(
            next_phys_state=(v_mag.astype(jnp.float32), theta.astype(jnp.float32), branch_mva),
            reward=jnp.asarray(0.0, dtype=jnp.float32),
            net_load_contrib=scaled_distribution_p_mw.astype(jnp.float32),
            actual_power=max_line_mva.astype(jnp.float32),
            raw_voltage_vio=voltage_vio,
            raw_substation_power_vio=line_vio,
            raw_voltage_margin=voltage_margin,
            raw_substation_power_margin=line_margin,
            normalised_voltage_vio=normalised_voltage_vio,
            normalised_substation_power_vio=normalised_line_vio,
            normalised_voltage_margin=normalised_voltage_margin,
            normalised_substation_power_margin=normalised_line_margin,
        )


@struct.dataclass
class BlockNetworkSimple:
    """
    Simplified network block for HEMS:
    - no power-flow
    - only aggregate active-power import/export at substation
    - computes scalar substation capacity penalties
    """
    substation_cap: float = struct.field(pytree_node=False, default=0.0)
    substation_cap_reverse: float = struct.field(pytree_node=False, default=0.0)
    episode_length: float = struct.field(pytree_node=False, default=96.0)
    overflow_penalty_coeff: float = struct.field(
        pytree_node=False, default=1.0
    )

    @classmethod
    def create(
        cls,
        substation_cap: float,
        substation_cap_reverse: float,
        episode_length: float = 96.0,
        overflow_penalty_coeff: float = 1.0,
    ):
        return cls(
            substation_cap=float(substation_cap),
            substation_cap_reverse=float(substation_cap_reverse),
            episode_length=float(episode_length),
            overflow_penalty_coeff=float(overflow_penalty_coeff),
        )

    def step(self, agent_loads: chex.Array) -> BlockStepResult:
        """
        Args:
            agent_loads: active net import of each agent (kW), shape [N_agents].
        """
        penalty_coeff = self.overflow_penalty_coeff
        substation_net_import = jnp.sum(agent_loads, axis=0)
        import_margin = substation_net_import - self.substation_cap
        export_margin = -substation_net_import - self.substation_cap_reverse
        substation_margin, raw_vio_kW = _combine_two_sided_margins(
            import_margin,
            export_margin,
        )
        import_vio = jax.nn.relu(import_margin)
        export_vio = jax.nn.relu(export_margin)
        # Keep the established violation calculation byte-for-byte additive;
        # the signed margin is a separate differentiable signal.
        raw_vio_kW = raw_vio_kW.astype(jnp.float32)

        cap_scale = jnp.maximum(
            jnp.asarray(max(self.substation_cap, self.substation_cap_reverse), dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        normalised_vio = (raw_vio_kW / cap_scale / self.episode_length).astype(jnp.float32)
        normalised_margin = (
            substation_margin / cap_scale / self.episode_length
        ).astype(jnp.float32)

        substation_penalty = import_vio * penalty_coeff
        substation_reverse_penalty = export_vio * penalty_coeff

        return BlockStepResult(
            next_phys_state=(substation_net_import, substation_penalty, substation_reverse_penalty),
            reward=-(substation_penalty + substation_reverse_penalty).astype(jnp.float32),
            net_load_contrib=substation_net_import.astype(jnp.float32),
            actual_power=jnp.array(0.0, dtype=jnp.float32),
            raw_cost=jnp.asarray(0.0, dtype=jnp.float32),
            raw_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_substation_power_vio=raw_vio_kW,
            raw_substation_power_margin=substation_margin.astype(jnp.float32),
            raw_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            raw_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_soc_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_substation_power_vio=normalised_vio,
            normalised_substation_power_margin=normalised_margin,
            normalised_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_end_temp_vio=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_ramp_vio=jnp.asarray(0.0, dtype=jnp.float32),
        )
