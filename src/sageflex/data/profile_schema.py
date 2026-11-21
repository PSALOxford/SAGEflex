"""Static profile requirements shared by the build and data layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class ProfileSignal:
    """One canonical signal, source unit, and optional inclusive bounds."""

    name: str
    unit: str
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        require_non_empty_string(self.name, "ProfileSignal.name")
        require_non_empty_string(self.unit, "ProfileSignal.unit")
        if "__" in self.unit:
            raise ValueError(
                "ProfileSignal.unit cannot contain '__'; manifest columns use "
                "exactly one '<signal>__<unit>' separator."
            )
        bounds = (
            ("minimum", self.minimum),
            ("maximum", self.maximum),
        )
        for field_name, value in bounds:
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"ProfileSignal.{field_name} must be a finite number or None."
                )
        if (
            self.minimum is not None
            and self.maximum is not None
            and float(self.minimum) > float(self.maximum)
        ):
            raise ValueError(
                "ProfileSignal.minimum must not exceed ProfileSignal.maximum."
            )

        for field_name, value in bounds:
            if value is None:
                continue
            with np.errstate(over="ignore", under="ignore"):
                runtime_value = np.float32(value)
            if not np.isfinite(runtime_value):
                raise ValueError(
                    f"ProfileSignal.{field_name} must remain finite in float32."
                )
            # Round outward so both the source endpoint and its stored float32
            # value remain inside the canonical inclusive interval.
            if field_name == "minimum" and float(runtime_value) > float(value):
                runtime_value = np.nextafter(
                    runtime_value,
                    np.float32(-np.inf),
                    dtype=np.float32,
                )
            if field_name == "maximum" and float(runtime_value) < float(value):
                runtime_value = np.nextafter(
                    runtime_value,
                    np.float32(np.inf),
                    dtype=np.float32,
                )
            if not np.isfinite(runtime_value):
                raise ValueError(
                    f"ProfileSignal.{field_name} must remain finite in float32."
                )
            object.__setattr__(self, field_name, float(runtime_value))
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(
                "ProfileSignal.minimum must not exceed ProfileSignal.maximum."
            )


@dataclass(frozen=True, slots=True)
class ProfileSchema:
    """Immutable source-data contract owned by an agent, device, or network."""

    group: str
    signals: tuple[ProfileSignal, ...]
    scale_parameter: str | None = None

    @property
    def signal_names(self) -> tuple[str, ...]:
        return tuple(signal.name for signal in self.signals)

    @property
    def signal_units(self) -> tuple[str, ...]:
        return tuple(signal.unit for signal in self.signals)


@dataclass(frozen=True, slots=True)
class ProfileTarget:
    """One agent, device, or network load that consumes a profile row."""

    target_index: int
    owner_index: int
    agent_name: str | None
    device_name: str | None
    scale: float
    network_target_name: str | None = None


@dataclass(frozen=True, slots=True)
class ProfileRequirement:
    """Build-layer request and optional signed net-demand observation signal.

    ``net_demand_signal`` names a device signal after target scaling, in kW.
    Its sign is +1 for consumption or -1 for generation; None/0 excludes the
    group from net-demand normalization without changing device execution.
    """

    schema: ProfileSchema
    target_kind: str
    targets: tuple[ProfileTarget, ...]
    net_demand_signal: str | None = None
    net_demand_sign: float = 0.0


@dataclass(frozen=True, slots=True)
class ResolvedProfileGroup:
    """Static compact-row mapping for one profile group.

    ``target_indices``, ``owner_indices``, and ``source_rows`` are read-only
    ``int32 (N_target,)`` arrays. ``scales`` is a read-only
    ``float32 (N_target,)`` array. Episode arrays remain compact and are not
    copied into this plan.
    """

    requirement: ProfileRequirement
    assignment_mode: str
    source_ids: tuple[str, ...]
    target_indices: np.ndarray
    owner_indices: np.ndarray
    source_rows: np.ndarray
    scales: np.ndarray

    def __post_init__(self) -> None:
        for name, dtype in (
            ("target_indices", np.int32),
            ("owner_indices", np.int32),
            ("source_rows", np.int32),
            ("scales", np.float32),
        ):
            array = np.array(getattr(self, name), dtype=dtype, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def group(self) -> str:
        return self.requirement.schema.group

    @property
    def signal_names(self) -> tuple[str, ...]:
        return self.requirement.schema.signal_names


@dataclass(frozen=True, slots=True)
class ResolvedProfilePlan:
    """Deterministic tuple of resolved groups in runtime storage order."""

    groups: tuple[ResolvedProfileGroup, ...]

    @property
    def group_names(self) -> tuple[str, ...]:
        return tuple(group.group for group in self.groups)

    def group(self, group_name: str) -> ResolvedProfileGroup:
        """Return one resolved group or fail rather than guessing an alias."""
        for group in self.groups:
            if group.group == group_name:
                return group
        raise KeyError(f"Profile group {group_name!r} is not in {self.group_names}.")


def profile_plan_manifest(plan: ResolvedProfilePlan) -> dict:
    """Describe exact source assignments without expanding target arrays to JSON."""
    groups = []
    for group in plan.groups:
        arrays = {}
        for name in ("target_indices", "owner_indices", "source_rows", "scales"):
            array = np.asarray(getattr(group, name))
            arrays[name] = dict(shape=list(array.shape), dtype=str(array.dtype),
                               sha256=hashlib.sha256(array.tobytes()).hexdigest())
        groups.append(dict(
            group=group.group, target_kind=group.requirement.target_kind,
            assignment_mode=group.assignment_mode,
            schema=asdict(group.requirement.schema),
            net_demand_signal=group.requirement.net_demand_signal,
            net_demand_sign=group.requirement.net_demand_sign,
            source_ids=list(group.source_ids), arrays=arrays))
    encoded = json.dumps(groups, sort_keys=True, separators=(",", ":")).encode()
    return dict(groups=groups, sha256=hashlib.sha256(encoded).hexdigest())


def resolve_profile_plan(
    requirements: tuple[ProfileRequirement, ...],
    *,
    source_ids_by_group: dict[str, tuple[str, ...]],
    assignment_by_group: dict[str, str],
    assignment_seed: int,
) -> ResolvedProfilePlan:
    """Compile source rows and scales without expanding compact profile data."""
    resolved_groups: list[ResolvedProfileGroup] = []
    for requirement in requirements:
        group_name = requirement.schema.group
        assignment_mode = require_assignment_mode(
            assignment_by_group[group_name],
            f"assignment_by_group[{group_name!r}]",
        )
        source_ids = source_ids_by_group[group_name]
        num_targets = len(requirement.targets)
        if assignment_mode == "shared" and len(source_ids) != 1:
            raise ValueError(
                f"Profile group {group_name!r} contains {len(source_ids)} "
                "source rows, expected exactly 1 for shared assignment."
            )
        if assignment_mode == "unique" and len(source_ids) != num_targets:
            raise ValueError(
                f"Profile group {group_name!r} contains {len(source_ids)} "
                f"source rows, expected {num_targets} for unique assignment."
            )
        if not source_ids:
            raise ValueError(
                f"Profile group {group_name!r} must contain at least one source."
            )

        if assignment_mode == "shared":
            source_rows = np.zeros((num_targets,), dtype=np.int32)
        elif assignment_mode == "unique":
            source_rows = np.arange(num_targets, dtype=np.int32)
        else:
            # Hashing the group name gives every group an independent stable
            # stream, so adding another group does not change existing maps.
            digest = hashlib.sha256(
                f"{assignment_seed}:{group_name}".encode("utf-8")
            ).digest()
            group_seed = int.from_bytes(digest[:8], "big", signed=False)
            source_rows = np.random.default_rng(group_seed).integers(
                0,
                len(source_ids),
                size=num_targets,
                dtype=np.int32,
            )
        resolved_groups.append(
            ResolvedProfileGroup(
                requirement=requirement,
                assignment_mode=assignment_mode,
                source_ids=source_ids,
                target_indices=np.asarray(
                    [target.target_index for target in requirement.targets],
                    dtype=np.int32,
                ),
                owner_indices=np.asarray(
                    [target.owner_index for target in requirement.targets],
                    dtype=np.int32,
                ),
                source_rows=source_rows,
                scales=np.asarray(
                    [target.scale for target in requirement.targets],
                    dtype=np.float32,
                ),
            )
        )
    return ResolvedProfilePlan(groups=tuple(resolved_groups))


ASSIGNMENT_MODES = ("shared", "unique", "sample_with_replacement")


def require_assignment_mode(value: object, context: str) -> str:
    """Require one public static profile assignment mode."""
    if type(value) is not str or value not in ASSIGNMENT_MODES:
        raise ValueError(
            f"{context} must be one of {ASSIGNMENT_MODES}; received {value!r}."
        )
    return value


def require_non_empty_string(value: object, context: str) -> str:
    """Require a non-empty string without implicit trimming or coercion."""
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a non-empty string.")
    if not value:
        raise ValueError(f"{context} must be a non-empty string.")
    if value != value.strip():
        raise ValueError(f"{context} must not contain surrounding whitespace.")
    return value
