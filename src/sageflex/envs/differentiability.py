"""Exact differentiability certificates for supported environment paths."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from typing import Literal, TYPE_CHECKING

from .environment_definition import DEFAULT_ENVIRONMENT_DEFINITION
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockNetworkSimple

if TYPE_CHECKING:
    from .hems import HEMS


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
    input_domain: tuple[str, ...]
    dtype: str
    nonsmooth_operations: tuple[str, ...]
    reason: str | None = None


HEMS_V0_ACTION_DIFFERENTIABILITY = DifferentiabilitySignature(
    certification_id="HEMS-v0/action-v1",
    status="certified",
    environment="HEMS-v0",
    network="BlockNetworkSimple",
    action_type="continuous",
    environment_logic="DEFAULT_ENVIRONMENT_DEFINITION",
    supported_device_types=("demand", "solar", "battery", "heat_pump", "gen"),
    device_modes=(
        "battery:sim_real=real,nonlinear_eff_mode=False",
        "heat_pump:sim_real=real",
        "gen:sim_real=real",
    ),
    derivative_inputs=("continuous_actions",),
    derivative_outputs=(
        "rewards",
        "raw_signed_constraint_margins",
        "normalised_signed_constraint_margins",
    ),
    input_domain=(
        "finite actions within each continuous action space",
        "fixed finite profiles, initial state, and environment parameters",
    ),
    dtype="float32",
    nonsmooth_operations=("abs", "clip", "maximum", "relu"),
)

DISTNET_V0_DIFFERENTIABILITY = replace(
    HEMS_V0_ACTION_DIFFERENTIABILITY,
    certification_id="DistNet-v0/pending",
    status="pending",
    environment="DistNet-v0",
    network="BlockNetwork",
    reason="The nonlinear distribution power-flow derivative path is pending.",
)

TRANSDISTNET_V0_DIFFERENTIABILITY = replace(
    HEMS_V0_ACTION_DIFFERENTIABILITY,
    certification_id="TransDistNet-v0/pending",
    status="pending",
    environment="TransDistNet-v0",
    network="BlockNetwork+BlockTransmissionNetwork",
    reason="The coupled distribution/transmission derivative path is pending.",
)


def _numeric_field_reasons(owner: str, value: object) -> list[str]:
    """Validate scalar numeric dataclass fields used by certified equations."""
    reasons: list[str] = []
    for field in fields(value):
        field_value = getattr(value, field.name)
        if isinstance(field_value, (str, bool)):
            continue
        try:
            scalar = float(field_value)
        except (TypeError, ValueError):
            reasons.append(f"{owner}.{field.name} must be scalar")
            continue
        if not math.isfinite(scalar):
            reasons.append(f"{owner}.{field.name} must be finite")
    return reasons


def hems_differentiability_signature(env: HEMS) -> DifferentiabilitySignature:
    """Return the certificate only when every tested HEMS condition is exact."""
    from .hems import HEMS

    reasons: list[str] = []
    if type(env) is not HEMS:
        reasons.append("environment class is not the built-in HEMS-v0")
    if type(env.network) is not BlockNetworkSimple:
        reasons.append("network is not exactly BlockNetworkSimple")
    if env.action_type != "continuous":
        reasons.append("action_type is not continuous")
    if env.environment_definition is not DEFAULT_ENVIRONMENT_DEFINITION:
        reasons.append("environment logic is not DEFAULT_ENVIRONMENT_DEFINITION")
    if not math.isfinite(env.dt) or env.dt <= 0:
        reasons.append("environment dt must be finite and > 0")
    if env.episode_length <= 0:
        reasons.append("episode_length must be > 0")

    reasons.extend(_numeric_field_reasons("network", env.network))
    if env.network.substation_cap < 0:
        reasons.append("network.substation_cap must be >= 0")
    if env.network.substation_cap_reverse < 0:
        reasons.append("network.substation_cap_reverse must be >= 0")

    for block_index, block in enumerate(env.all_device_instances):
        block_name = f"device[{block_index}] {type(block).__name__}"
        if isinstance(block, (BlockBattery, BlockHeatPump, BlockGen)):
            reasons.extend(_numeric_field_reasons(block_name, block))
        if isinstance(block, (BlockBattery, BlockHeatPump, BlockGen)) and (
            block.action_type != "continuous"
        ):
            reasons.append("device action_type is not continuous")
        if isinstance(block, BlockBattery) and (
            block.sim_real != "real" or block.nonlinear_eff_mode
        ):
            reasons.append("battery mode is outside the certified scope")
        elif isinstance(block, (BlockHeatPump, BlockGen)) and block.sim_real != "real":
            reasons.append("controllable device mode is outside the certified scope")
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
        return HEMS_V0_ACTION_DIFFERENTIABILITY
    return replace(
        HEMS_V0_ACTION_DIFFERENTIABILITY,
        status="pending",
        reason="; ".join(dict.fromkeys(reasons)),
    )
