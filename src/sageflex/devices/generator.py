"""Generator configuration and physical equations."""

import operator
from typing import Any, Mapping, Self

import chex
import jax.numpy as jnp
import numpy as np
from flax import struct

from sageflex.env_tools.numerics import (
    _normalisation_upper_bound,
)
from sageflex.env_tools.numerics import (
    float32_ceiling as _float32_ceiling,
)
from sageflex.envs.types import EnvState
from sageflex.env_tools.spaces import Box, Discrete

from .types import (
    BlockStepResult,
    ConstraintNumericBounds,
    DeviceNumericBounds,
    _combine_two_sided_margin,
)


def _generator_maximum_fuel_cost(
    maximum_power: float,
    linear_coefficient: float,
    quadratic_coefficient: float,
    dt: float,
) -> np.float32:
    """Return a conservative float32 bound for maximum generator cost."""
    # XLA may fuse the products while NumPy evaluates them sequentially. Use
    # directed float32 ceilings for both associations. All terms are
    # non-negative, so the maximum occurs at ``maximum_power``.
    linear_product = _float32_ceiling(
        float(maximum_power) * float(linear_coefficient),
        "generator maximum fuel cost (linear product)",
    )
    linear_sequential = _float32_ceiling(
        float(linear_product) * float(dt),
        "generator maximum fuel cost (linear term)",
    )
    linear_fused = _float32_ceiling(
        float(maximum_power) * float(linear_coefficient) * float(dt),
        "generator maximum fuel cost (fused linear term)",
    )
    quadratic_product = _float32_ceiling(
        float(maximum_power) * float(quadratic_coefficient),
        "generator maximum fuel cost (quadratic product)",
    )
    quadratic_sequential = _float32_ceiling(
        float(quadratic_product) * float(dt),
        "generator maximum fuel cost (quadratic term)",
    )
    quadratic_fused = _float32_ceiling(
        float(maximum_power) * float(quadratic_coefficient) * float(dt),
        "generator maximum fuel cost (fused quadratic term)",
    )
    sequential_sum = _float32_ceiling(
        float(max(linear_sequential, linear_fused))
        + float(max(quadratic_sequential, quadratic_fused)),
        "generator maximum fuel cost",
    )
    fused_sum = _float32_ceiling(
        float(maximum_power) * float(linear_coefficient) * float(dt)
        + float(maximum_power) * float(quadratic_coefficient) * float(dt),
        "generator maximum fused fuel cost",
    )
    return np.float32(max(sequential_sum, fused_sum))


@struct.dataclass
class BlockGen:
    """Dispatchable generator with output and ramp dynamics."""

    # --- Physical Parameters ---
    p_min: chex.Array
    p_max: chex.Array
    ramp_up: chex.Array
    ramp_down: chex.Array
    ramp_normalisation: chex.Array  # float32 scalar, precomputed on the host
    # Construction-only float32 vectors with shape (1,) in DeviceSpec order.
    raw_violation_bounds: chex.Array
    normalised_violation_bounds: chex.Array

    # Economics
    # Near the mean Agile export price to avoid trivial always-on generation.
    cost_coeff_linear: float = 0.0916
    cost_coeff_quad: float = 0.01

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: int = struct.field(pytree_node=False, default=48)
    action_dim: int = struct.field(pytree_node=False, default=1)
    discrete_action_bins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    # Adjust only the realised device transition; margins keep the request.
    device_safe_clipping: bool = struct.field(pytree_node=False, default=True)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scale: float,
        default_action_type: str,
    ) -> Self:
        """Build one dispatchable generator from its explicit config."""
        scale = float(np.float32(float(capacity_scale)))
        p_min_unscaled = float(np.float32(float(config.get("p_min", 0.0))))
        p_max_unscaled = float(np.float32(float(config.get("p_max", 10.0))))
        p_min = float(np.float32(float(p_min_unscaled * scale)))
        p_max = float(np.float32(float(p_max_unscaled * scale)))
        ramp_up = float(np.float32(float(config.get("ramp_up", 1.0))))
        ramp_down = float(np.float32(float(config.get("ramp_down", 1.0))))
        (
            action_dim,
            discrete_action_bins,
            action_type,
            device_safe_clipping,
        ) = (
            config.get("action_dim", 1),
            config.get("discrete_action_bins", 5),
            config.get("action_type", default_action_type),
            config.get("device_safe_clipping", True),
        )
        cost_coeff_linear = float(
            np.float32(float(config.get("cost_coeff_linear", 0.0916)))
        )
        cost_coeff_quad = float(np.float32(float(config.get("cost_coeff_quad", 0.01))))
        runtime_dt = float(np.float32(float(dt)))
        runtime_episode_length = int(operator.index(episode_length))
        episode_length_f32 = np.float32(runtime_episode_length)
        with np.errstate(
            over="ignore", under="ignore", divide="ignore", invalid="ignore"
        ):
            ramp_denominator = np.float32(
                np.float32(ramp_up + ramp_down)
                * np.float32(0.5)
                * np.float32(p_max)
                * episode_length_f32
            )
        maximum_normalised_ramp = _normalisation_upper_bound(
            "generator maximum normalised ramp violation",
            p_max,
            float(ramp_denominator),
        )
        return cls(
            p_min=jnp.asarray(p_min, dtype=jnp.float32),
            p_max=jnp.asarray(p_max, dtype=jnp.float32),
            ramp_up=jnp.asarray(ramp_up, dtype=jnp.float32),
            ramp_down=jnp.asarray(ramp_down, dtype=jnp.float32),
            ramp_normalisation=jnp.asarray(ramp_denominator, dtype=jnp.float32),
            raw_violation_bounds=jnp.asarray(
                [p_max],
                dtype=jnp.float32,
            ),
            normalised_violation_bounds=jnp.asarray(
                [maximum_normalised_ramp],
                dtype=jnp.float32,
            ),
            cost_coeff_linear=cost_coeff_linear,
            cost_coeff_quad=cost_coeff_quad,
            dt=runtime_dt,
            episode_length=runtime_episode_length,
            action_dim=action_dim,
            discrete_action_bins=discrete_action_bins,
            action_type=action_type,
            device_safe_clipping=device_safe_clipping,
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
        device_index: int,
        remaining_episode_fraction: chex.Numeric,
        profile_values: Mapping[str, chex.Array],
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized output and zero urgency."""
        del remaining_episode_fraction, profile_values
        current_power = jnp.asarray(
            global_state.previous_generator_power_kW[device_index],
            dtype=jnp.float32,
        )
        p_max = jnp.asarray(self.p_max, dtype=jnp.float32)
        resource = current_power / p_max
        urgency = jnp.asarray(0.0, dtype=jnp.float32)
        return resource.astype(jnp.float32), urgency

    def metadata_values(
        self,
    ) -> tuple[chex.Array, chex.Array, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.p_max, self.p_max, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        """Return meter, local-cost, and named violation maxima."""
        maximum_power = float(self.p_max)
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(maximum_power),
            local_cost_abs=_generator_maximum_fuel_cost(
                maximum_power,
                self.cost_coeff_linear,
                self.cost_coeff_quad,
                self.dt,
            ),
            constraints=(
                ConstraintNumericBounds(
                    "gen_ramp",
                    np.float32(self.raw_violation_bounds[0]),
                    np.float32(self.normalised_violation_bounds[0]),
                ),
            ),
        )

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.discrete_action_bins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(f"Unsupported generator action_type={self.action_type!r}.")

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (
                raw_action.astype(jnp.float32) / (self.discrete_action_bins - 1)
            ) * 2.0 - 1.0
        else:
            raise ValueError(f"Unsupported generator action_type={self.action_type!r}.")

        sig_01 = (sig + 1.0) / 2.0
        target_p = self.p_min + sig_01 * (self.p_max - self.p_min)
        # Preserve the configured endpoints despite float32 add/sub rounding.
        return jnp.clip(target_p, self.p_min, self.p_max)

    def step(
        self,
        global_state: EnvState,
        raw_action: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Decode one policy action, then execute the physical generator model."""
        requested_power_kW = self.decode_action(raw_action)
        return self.step_from_requested_power(
            global_state,
            requested_power_kW,
            device_index,
            profile_values,
        )

    def step_from_requested_power(
        self,
        global_state: EnvState,
        requested_power_kW: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Execute the generator model from its requested electrical power."""
        del profile_values
        # 1. Physics: Calculate Next Power
        current_power = global_state.previous_generator_power_kW[device_index]

        target_p = requested_power_kW

        delta_req = target_p - current_power

        if self.device_safe_clipping:
            delta_clipped = jnp.clip(
                delta_req,
                -self.ramp_down * self.p_max * self.dt,
                self.ramp_up * self.p_max * self.dt,
            )
            next_p_phys = current_power + delta_clipped
            next_p = jnp.clip(next_p_phys, self.p_min, self.p_max)
        else:
            next_p = target_p

        # 2. Net Load Calculation (Generator reduces load)
        actual_power_gen = next_p
        # Generator output reduces net load.
        net_load_local = -actual_power_gen.sum()

        # Grid import/export is accounted for once at the logical-agent meter.
        # Multiply each coefficient by power before adding. This avoids both
        # ``p**2`` overflow and overflow from adding two large coefficients
        # when the reachable power itself is small.
        # NVIDIA fast division can make the exact endpoint ``p_max / p_max``
        # one ULP larger than one. The physical generation fraction is closed
        # on [0, 1], so enforce that domain before evaluating quadratic cost.
        normalised_power = jnp.clip(
            actual_power_gen / self.p_max,
            0.0,
            1.0,
        )
        linear_cost = actual_power_gen * self.cost_coeff_linear * self.dt
        quadratic_cost = (
            actual_power_gen * self.cost_coeff_quad * normalised_power * self.dt
        )
        fuel_cost = linear_cost + quadratic_cost

        # Positive margin means the requested change exceeds either ramp limit.
        # Monitoring is independent of device-local clipping: researchers can
        # compare the requested ramp violation under either transition model.
        ramp_margin = _combine_two_sided_margin(
            delta_req - self.ramp_up * self.p_max * self.dt,
            -delta_req - self.ramp_down * self.p_max * self.dt,
        )
        phys_ramp_margin = ramp_margin.mean().astype(jnp.float32)
        norm_ramp_margin = (
            (ramp_margin / self.ramp_normalisation).mean().astype(jnp.float32)
        )

        return BlockStepResult(
            next_phys_state=next_p.squeeze(),
            net_load_contrib=net_load_local,
            actual_power=jnp.sum(actual_power_gen, dtype=jnp.float32),
            raw_cost=jnp.sum(fuel_cost).astype(jnp.float32),
            raw_ramp_margin=phys_ramp_margin,
            normalised_ramp_margin=norm_ramp_margin,
        )


from .types import ConstraintSpec, DeviceSpec, StateTelemetry

DEVICE_SPEC = DeviceSpec(
    type_name="gen",
    block_class=BlockGen,
    controllable=True,
    state_field="previous_generator_power_kW",
    constraints=(
        ConstraintSpec(
            name="gen_ramp",
            raw_name="gen_ramp_kW",
            raw_margin_field="raw_ramp_margin",
            normalised_margin_field="normalised_ramp_margin",
        ),
    ),
    type_code=2,
    q_over_p=0.2,
    state_telemetry=StateTelemetry(name="generator_power_kW", unit="kW"),
)
