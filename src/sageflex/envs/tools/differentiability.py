"""Exact differentiability certificates for supported environment paths."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from typing import Any, Literal

import numpy as np

from .logic import DEFAULT_ENV_LOGIC
from ..env_blocks import BlockBattery, BlockGen, BlockHeatPump
from ..networks.copper_plate import CopperPlateNetwork

@dataclass(frozen=True, slots=True)
class DifferentiabilitySignature:
    """Static scope of a tested derivative contract."""

    certification_id: str
    status: Literal["certified", "pending"]
    environment: str
    network: str
    action_type: str
    environment_logic: str
    supported_device_types: tuple[str, ...]
    device_modes: tuple[str, ...]
    derivative_inputs: tuple[str, ...]
    derivative_outputs: tuple[str, ...]
    derivative_directions: tuple[str, ...]
    input_domain: tuple[str, ...]
    reset_domain: tuple[str, ...]
    dtype: str
    nonsmooth_operations: tuple[str, ...]
    derivative_parameters: tuple[str, ...] = ()
    reason: str | None = None


HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY = DifferentiabilitySignature(
    certification_id="hems-copper-plate/action-v2",
    status="certified",
    environment="HEMS-v0",
    network="CopperPlateNetwork",
    action_type="continuous",
    environment_logic="DEFAULT_ENV_LOGIC",
    supported_device_types=("demand", "solar", "battery", "heat_pump", "gen"),
    device_modes=(
        "battery:device_safe_clipping=True,use_nonlinear_efficiency=False",
        "heat_pump:device_safe_clipping=True",
        "gen:device_safe_clipping=True",
    ),
    derivative_inputs=("continuous_actions",),
    derivative_outputs=(
        "TimeStep.rewards['home']",
        "TimeStep.constraints.raw_agent_margins['soc_step_kWh']",
        "TimeStep.constraints.raw_agent_margins['soc_end_kWh']",
        "TimeStep.constraints.raw_agent_margins['temp_step_degC']",
        "TimeStep.constraints.raw_agent_margins['temp_end_degC']",
        "TimeStep.constraints.raw_agent_margins['gen_ramp_kW']",
        "TimeStep.constraints.raw_global_margins['substation_kW']",
    ),
    derivative_directions=(
        "continuous_actions->rewards",
        "continuous_actions->raw_signed_constraint_margins",
    ),
    input_domain=(
        "finite actions within each continuous action space",
        "the exact certified four-step profile fixture",
        "the exact certified environment parameters",
    ),
    reset_domain=(
        "reset_from_state with field order (soc, indoor_temp, previous_generator_power)",
        "soc=float32[5] values [0, 0, 5, 0, 0]",
        "indoor_temp=float32[5] values [0, 0, 0, 20, 0]",
        "previous_generator_power=float32[5] values [0, 0, 0, 0, 0]",
    ),
    dtype="float32",
    nonsmooth_operations=("abs", "clip", "maximum", "relu"),
)

# Physical-state field order is ``soc``, ``indoor_temp``, ``previous_generator_power``.
# Plain tuples keep certificate metadata independent of the JAX runtime.
HEMS_CERTIFIED_INITIAL_STATE = (
    (0.0, 0.0, 5.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 20.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0),
)

DISTNET_V0_DIFFERENTIABILITY = DifferentiabilitySignature(
    certification_id="DistNet-v0/pending",
    status="pending",
    environment="DistNet-v0",
    network="DistributionNetwork",
    action_type="none certified",
    environment_logic="none certified",
    supported_device_types=(),
    device_modes=(),
    derivative_inputs=(),
    derivative_outputs=(),
    derivative_directions=(),
    input_domain=(),
    reset_domain=(),
    dtype="none certified",
    nonsmooth_operations=(),
    reason="The nonlinear distribution power-flow derivative path is pending.",
)

DISTNET_IMPLICIT_ACTION_DIFFERENTIABILITY = DifferentiabilitySignature(
    certification_id="distnet-implicit/action-v1",
    status="certified",
    environment="DistNet-v0",
    network="DistributionNetwork[implicit_bicgstab]",
    action_type="continuous",
    environment_logic="DEFAULT_ENV_LOGIC",
    supported_device_types=("demand", "solar", "battery", "heat_pump", "gen"),
    device_modes=(
        "battery:device_safe_clipping=True,use_nonlinear_efficiency=False",
        "heat_pump:device_safe_clipping=True",
        "gen:device_safe_clipping=True",
    ),
    derivative_inputs=("continuous_actions",),
    derivative_outputs=(
        "TimeStep.rewards[*]",
        "TimeStep.constraints.normalised_agent_violations[*]",
        "TimeStep.constraints.normalised_global_violations['voltage']",
    ),
    derivative_directions=(
        "continuous_actions->rewards",
        "continuous_actions->normalised_continuous_constraint_violations",
    ),
    input_domain=(
        "finite actions within each continuous action space",
        "verified finite profile data within each declared schema domain",
        "converged built-in IEEE13, EULV-reduced, or IEEE123 power flow",
        "implicit adjoint residual norm no larger than "
        "1e-9 * max(cotangent norm, 1)",
    ),
    reset_domain=("states produced by the built-in DistNet reset path",),
    dtype="float32 environment boundary; float64/complex128 power flow and adjoint",
    nonsmooth_operations=("abs", "clip", "maximum", "relu", "max"),
)

TRANSDISTNET_V0_DIFFERENTIABILITY = DifferentiabilitySignature(
    certification_id="TransDistNet-v0/pending",
    status="pending",
    environment="TransDistNet-v0",
    network="TransmissionDistributionNetwork",
    action_type="none certified",
    environment_logic="none certified",
    supported_device_types=(),
    device_modes=(),
    derivative_inputs=(),
    derivative_outputs=(),
    derivative_directions=(),
    input_domain=(),
    reset_domain=(),
    dtype="none certified",
    nonsmooth_operations=(),
    reason="The coupled distribution/transmission derivative path is pending.",
)


# This is the resolved ``device_configs`` tuple from the only fleet whose full
# action Jacobian is retained as evidence. Keeping it readable makes certificate
# scope changes deliberate and reviewable instead of hiding them in a hash.
_CERTIFIED_HEMS_DEVICE_CONFIGS = (
    (("device_name", "demand"), ("peak_power_kW", 3.0), ("type", "demand")),
    (("device_name", "solar"), ("peak_power_kW", 1.0), ("type", "solar")),
    (
        ("action_dim", 1),
        ("action_type", "continuous"),
        ("capacity", 20.0),
        ("device_name", "battery"),
        ("device_safe_clipping", True),
        ("discrete_action_bins", 5),
        ("end_soc_target", 5.0),
        ("max_power", 5.0),
        ("type", "battery"),
        ("use_nonlinear_efficiency", False),
    ),
    (
        ("action_dim", 1),
        ("action_type", "continuous"),
        ("device_name", "heat_pump"),
        ("discrete_action_bins", 5),
        ("p_rated", 4.0),
        ("theta_r", 20.0),
        ("type", "heat_pump"),
    ),
    (
        ("action_dim", 1),
        ("action_type", "continuous"),
        ("device_name", "generator"),
        ("discrete_action_bins", 5),
        ("p_max", 5.0),
        ("p_min", 0.0),
        ("ramp_down", 0.1),
        ("ramp_up", 0.1),
        ("type", "gen"),
    ),
)

_CERTIFIED_HEMS_PROFILES = {
    "agent": {
        "import_price": np.full((1, 4), 0.2, dtype=np.float32),
        "export_price": np.full((1, 4), 0.1, dtype=np.float32),
    },
    "demand": {
        "demand": np.full((1, 4), 1.0, dtype=np.float32),
    },
    "solar": {
        "solar": np.full((1, 4), 1.0, dtype=np.float32),
    },
    "heat_pump": {
        "outdoor_temp": np.full((1, 4), 15.0, dtype=np.float32),
    },
}


def _resolved_device_configs(env: Any) -> tuple[tuple[tuple[str, object], ...], ...]:
    """Return the scalar resolved config representation used by the fixture."""
    return tuple(
        tuple(sorted((str(key), value) for key, value in config.items()))
        for config in env.device_configs
    )


def _numeric_field_reasons(owner: str, value: object) -> list[str]:
    """Validate numeric dataclass fields used by certified equations."""
    reasons: list[str] = []
    for field in fields(value):
        field_value = getattr(value, field.name)
        if isinstance(field_value, (str, bool)):
            continue
        try:
            numeric = np.asarray(field_value)
        except (TypeError, ValueError):
            reasons.append(f"{owner}.{field.name} must be numeric")
            continue
        if not np.issubdtype(numeric.dtype, np.number):
            reasons.append(f"{owner}.{field.name} must be numeric")
        elif not np.all(np.isfinite(numeric)):
            reasons.append(f"{owner}.{field.name} must be finite")
    return reasons


def _has_certified_profiles(env: Any) -> bool:
    """Match every executable split to the single retained profile episode."""
    provider = env.episode_provider
    checked_episode = False
    for split in ("train", "validation", "test"):
        if split not in provider.allowed_splits:
            continue
        try:
            episode_count = provider.get_split_episode_count(split)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        # This certificate deliberately covers one fixed episode, not a value
        # range inferred from one sample of a larger dataset.
        if episode_count > 1:
            return False
        for episode_index in range(episode_count):
            try:
                episode = provider.get_episode_profiles(
                    episode_index, split=split
                )
            except (IndexError, KeyError, TypeError, ValueError):
                return False
            checked_episode = True
            if set(episode) != set(_CERTIFIED_HEMS_PROFILES):
                return False
            for group_name, expected_signals in _CERTIFIED_HEMS_PROFILES.items():
                actual_signals = episode[group_name]
                if set(actual_signals) != set(expected_signals):
                    return False
                for signal_name, expected in expected_signals.items():
                    actual = np.asarray(actual_signals[signal_name])
                    if actual.dtype != np.float32 or not np.array_equal(
                        actual,
                        expected,
                    ):
                        return False
    return checked_episode


def hems_differentiability_signature(
    env: Any,
    *,
    expected_environment_type: type[Any],
) -> DifferentiabilitySignature:
    """Return the certificate only when every tested HEMS condition is exact."""
    reasons: list[str] = []
    if type(env) is not expected_environment_type:
        reasons.append("environment class is not the built-in HEMS-v0")
    certified_network = type(env.network) is CopperPlateNetwork
    if not certified_network:
        reasons.append("network block is not exactly CopperPlateNetwork")
    if env.action_type != "continuous":
        reasons.append("action_type is not continuous")
    if env.env_logic is not DEFAULT_ENV_LOGIC:
        reasons.append("environment logic is not DEFAULT_ENV_LOGIC")
    if not math.isfinite(env.dt) or env.dt <= 0:
        reasons.append("environment dt must be finite and > 0")
    if env.episode_length <= 0:
        reasons.append("episode_length must be > 0")

    exact_fixture = (
        env.dt == 1.0
        and env.episode_length == 4
        and env.num_agents == 1
        and tuple(env.agents) == ("home",)
        and _resolved_device_configs(env) == _CERTIFIED_HEMS_DEVICE_CONFIGS
        and certified_network
        and env.network.num_meters == 1
        and env.network.substation_import_limit_kW == 10.0
        and env.network.substation_export_limit_kW == 8.0
        and type(env.environment_parameters.capacity_scale) is float
        and env.environment_parameters.capacity_scale == 1.0
        and type(env.environment_parameters.solver_failure_penalty) is float
        and env.environment_parameters.solver_failure_penalty == 1.0
        and _has_certified_profiles(env)
    )
    if not exact_fixture:
        reasons.append(
            "resolved fleet and static parameters do not match the certified fixture"
        )

    if certified_network:
        reasons.extend(
            _numeric_field_reasons("network", env.network)
        )
        if env.network.substation_import_limit_kW < 0:
            reasons.append("network.substation_import_limit_kW must be >= 0")
        if env.network.substation_export_limit_kW < 0:
            reasons.append(
                "network.substation_export_limit_kW must be >= 0"
            )

    for block_index, block in enumerate(env.all_device_instances):
        block_name = f"device[{block_index}] {type(block).__name__}"
        if isinstance(block, (BlockBattery, BlockHeatPump, BlockGen)):
            reasons.extend(_numeric_field_reasons(block_name, block))
        if isinstance(block, (BlockBattery, BlockHeatPump, BlockGen)) and (
            block.action_type != "continuous"
        ):
            reasons.append("device action_type is not continuous")
        if isinstance(block, BlockBattery) and (
            not block.device_safe_clipping or block.use_nonlinear_efficiency
        ):
            reasons.append("battery mode is outside the certified scope")
        elif (
            isinstance(block, (BlockHeatPump, BlockGen))
            and not block.device_safe_clipping
        ):
            reasons.append(
                "controllable device mode is outside the certified scope"
            )
        if isinstance(block, BlockBattery):
            positive_fields = (
                "battery_capacity",
                "max_power",
                "end_soc_target",
                "charge_eff",
                "discharge_eff",
                "dt",
                "episode_length",
            )
        elif isinstance(block, BlockHeatPump):
            positive_fields = (
                "c_th",
                "r_th",
                "p_rated",
                "p_rated_ref",
                "cop",
                "deadband",
                "dt",
                "episode_length",
            )
        elif isinstance(block, BlockGen):
            positive_fields = ("p_max", "dt", "episode_length")
            if float(block.ramp_up) < 0 or float(block.ramp_down) < 0:
                reasons.append(f"{block_name} ramp limits must be >= 0")
            if float(block.ramp_up + block.ramp_down) <= 0:
                reasons.append(f"{block_name} ramp denominator must be > 0")
        else:
            positive_fields = ()
        for field_name in positive_fields:
            if float(getattr(block, field_name)) <= 0:
                reasons.append(f"{block_name}.{field_name} must be > 0")

    if not reasons:
        return HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY
    return replace(
        HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY,
        status="pending",
        reason="; ".join(dict.fromkeys(reasons)),
    )


def distnet_differentiability_signature(
    env: Any,
    *,
    expected_environment_type: type[Any],
) -> DifferentiabilitySignature:
    """Certify only the tested built-in implicit distribution path."""
    from ..networks.distribution import DistributionNetwork

    reasons: list[str] = []
    if type(env) is not expected_environment_type:
        reasons.append("environment class is not the built-in DistNet-v0")
    if type(env.network) is not DistributionNetwork:
        reasons.append("network block is not exactly DistributionNetwork")
    else:
        if env.network.distribution_pf_mode != "implicit_bicgstab":
            reasons.append("distribution_pf_mode is not implicit_bicgstab")
        if env.network.feeder.network_name not in (
            "ieee13",
            "eulv_reduced",
            "ieee123",
        ):
            reasons.append(
                "feeder topology is outside the certified IEEE13, "
                "EULV-reduced, and IEEE123 set"
            )
    if env.action_type != "continuous":
        reasons.append("action_type is not continuous")
    if env.env_logic is not DEFAULT_ENV_LOGIC:
        reasons.append("environment logic is not DEFAULT_ENV_LOGIC")
    if not math.isfinite(env.dt) or env.dt <= 0:
        reasons.append("environment dt must be finite and > 0")
    if env.episode_length <= 0:
        reasons.append("episode_length must be > 0")

    for block_index, block in enumerate(env.all_device_instances):
        block_name = f"device[{block_index}] {type(block).__name__}"
        if isinstance(block, (BlockBattery, BlockHeatPump, BlockGen)):
            reasons.extend(_numeric_field_reasons(block_name, block))
            if block.action_type != "continuous":
                reasons.append("every controllable device must use continuous actions")
            if not block.device_safe_clipping:
                reasons.append(
                    "every controllable device must enable device_safe_clipping"
                )
        if isinstance(block, BlockBattery) and block.use_nonlinear_efficiency:
            reasons.append("nonlinear battery efficiency is outside the certified scope")

    if reasons:
        return replace(
            DISTNET_V0_DIFFERENTIABILITY,
            reason="; ".join(dict.fromkeys(reasons)),
        )
    return DISTNET_IMPLICIT_ACTION_DIFFERENTIABILITY
