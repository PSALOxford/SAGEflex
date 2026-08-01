"""Static profile requirements shared by the build and data layers."""

from __future__ import annotations

from dataclasses import dataclass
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
        require_exact_name(self.name, "ProfileSignal.name")
        require_exact_name(self.unit, "ProfileSignal.unit")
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
    """Immutable source-data contract owned by an agent or device spec."""

    group: str
    signals: tuple[ProfileSignal, ...]
    scale_parameter: str | None = None

    def __post_init__(self) -> None:
        require_exact_name(self.group, "ProfileSchema.group")
        if not isinstance(self.signals, tuple) or not self.signals:
            raise TypeError("ProfileSchema.signals must be a non-empty tuple.")
        if any(not isinstance(signal, ProfileSignal) for signal in self.signals):
            raise TypeError(
                "ProfileSchema.signals must contain only ProfileSignal values."
            )
        signal_names = tuple(signal.name for signal in self.signals)
        if len(set(signal_names)) != len(signal_names):
            raise ValueError(
                f"ProfileSchema {self.group!r} has duplicate signals: "
                f"{signal_names}."
            )
        if self.scale_parameter is not None:
            require_exact_name(
                self.scale_parameter,
                f"ProfileSchema {self.group!r} scale_parameter",
            )
            if len(self.signals) != 1:
                raise ValueError(
                    f"ProfileSchema {self.group!r} may define scale_parameter "
                    "only when it has exactly one signal."
                )

    @property
    def signal_names(self) -> tuple[str, ...]:
        return tuple(signal.name for signal in self.signals)

    @property
    def signal_units(self) -> tuple[str, ...]:
        return tuple(signal.unit for signal in self.signals)


@dataclass(frozen=True, slots=True)
class ProfileTarget:
    """One configured agent or device that consumes a compact profile row."""

    target_index: int
    owner_index: int
    agent_name: str
    device_name: str | None
    scale: float

    def __post_init__(self) -> None:
        if type(self.target_index) is not int or self.target_index < 0:
            raise ValueError(
                "ProfileTarget.target_index must be a non-negative int."
            )
        if type(self.owner_index) is not int or self.owner_index < 0:
            raise ValueError("ProfileTarget.owner_index must be a non-negative int.")
        require_exact_name(self.agent_name, "ProfileTarget.agent_name")
        if self.device_name is not None:
            require_exact_name(self.device_name, "ProfileTarget.device_name")
        if (
            isinstance(self.scale, bool)
            or not isinstance(self.scale, (int, float))
            or not np.isfinite(self.scale)
            or self.scale <= 0.0
        ):
            raise ValueError("ProfileTarget.scale must be finite and positive.")


@dataclass(frozen=True, slots=True)
class ProfileRequirement:
    """Build-layer request for one compact profile group."""

    schema: ProfileSchema
    target_kind: str
    targets: tuple[ProfileTarget, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.schema, ProfileSchema):
            raise TypeError("ProfileRequirement.schema must be a ProfileSchema.")
        if self.target_kind not in {"agent", "device"}:
            raise ValueError(
                "ProfileRequirement.target_kind must be 'agent' or 'device'."
            )
        if not isinstance(self.targets, tuple) or not self.targets:
            raise TypeError("ProfileRequirement.targets must be a non-empty tuple.")
        if any(not isinstance(target, ProfileTarget) for target in self.targets):
            raise TypeError(
                "ProfileRequirement.targets must contain only ProfileTarget values."
            )
        if self.target_kind == "agent" and any(
            target.device_name is not None for target in self.targets
        ):
            raise ValueError("Agent profile targets must not define device_name.")
        if self.target_kind == "device" and any(
            target.device_name is None for target in self.targets
        ):
            raise ValueError("Device profile targets must define device_name.")
        target_indices = tuple(target.target_index for target in self.targets)
        if len(set(target_indices)) != len(target_indices):
            raise ValueError(
                f"ProfileRequirement {self.schema.group!r} has duplicate "
                f"target indices: {target_indices}."
            )


@dataclass(frozen=True, slots=True)
class ResolvedProfileGroup:
    """Static compact-row mapping for one profile group.

    ``target_indices``, ``owner_indices``, and ``source_rows`` are read-only
    ``int32 (N_target,)`` arrays. ``scales`` is a read-only
    ``float32 (N_target,)`` array. Episode arrays remain compact and are not
    copied into this plan.
    """

    requirement: ProfileRequirement
    source_ids: tuple[str, ...]
    target_indices: np.ndarray
    owner_indices: np.ndarray
    source_rows: np.ndarray
    scales: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.requirement, ProfileRequirement):
            raise TypeError(
                "ResolvedProfileGroup.requirement must be a ProfileRequirement."
            )
        if (
            not isinstance(self.source_ids, tuple)
            or not self.source_ids
            or any(
                not isinstance(source_id, str) or not source_id
                for source_id in self.source_ids
            )
            or len(set(self.source_ids)) != len(self.source_ids)
        ):
            raise ValueError(
                "ResolvedProfileGroup.source_ids must be a non-empty unique "
                "tuple of strings."
            )

        num_targets = len(self.requirement.targets)
        target_indices = _readonly_vector(
            self.target_indices,
            np.dtype(np.int32),
            num_targets,
            "target_indices",
        )
        owner_indices = _readonly_vector(
            self.owner_indices,
            np.dtype(np.int32),
            num_targets,
            "owner_indices",
        )
        source_rows = _readonly_vector(
            self.source_rows,
            np.dtype(np.int32),
            num_targets,
            "source_rows",
        )
        scales = _readonly_vector(
            self.scales,
            np.dtype(np.float32),
            num_targets,
            "scales",
        )
        if np.any(source_rows < 0) or np.any(source_rows >= len(self.source_ids)):
            raise ValueError(
                f"Resolved profile group {self.group!r} source_rows must index "
                f"{len(self.source_ids)} compact rows."
            )
        if not np.isfinite(scales).all() or np.any(scales <= 0.0):
            raise ValueError(
                f"Resolved profile group {self.group!r} scales must be finite "
                "and positive."
            )
        expected_target_indices = np.asarray(
            [target.target_index for target in self.requirement.targets],
            dtype=np.int32,
        )
        expected_owner_indices = np.asarray(
            [target.owner_index for target in self.requirement.targets],
            dtype=np.int32,
        )
        expected_scales = np.asarray(
            [target.scale for target in self.requirement.targets],
            dtype=np.float32,
        )
        for name, received, expected in (
            ("target_indices", target_indices, expected_target_indices),
            ("owner_indices", owner_indices, expected_owner_indices),
            ("scales", scales, expected_scales),
        ):
            if not np.array_equal(received, expected):
                raise ValueError(
                    f"Resolved profile group {self.group!r} {name} must "
                    "match its ProfileRequirement targets exactly."
                )

        object.__setattr__(self, "target_indices", target_indices)
        object.__setattr__(self, "owner_indices", owner_indices)
        object.__setattr__(self, "source_rows", source_rows)
        object.__setattr__(self, "scales", scales)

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

    def __post_init__(self) -> None:
        if not isinstance(self.groups, tuple) or not self.groups:
            raise TypeError("ResolvedProfilePlan.groups must be a non-empty tuple.")
        if any(not isinstance(group, ResolvedProfileGroup) for group in self.groups):
            raise TypeError(
                "ResolvedProfilePlan.groups must contain ResolvedProfileGroup values."
            )
        group_names = tuple(group.group for group in self.groups)
        if len(set(group_names)) != len(group_names):
            raise ValueError(
                f"ResolvedProfilePlan has duplicate groups: {group_names}."
            )

    @property
    def group_names(self) -> tuple[str, ...]:
        return tuple(group.group for group in self.groups)

    def group(self, group_name: str) -> ResolvedProfileGroup:
        """Return one resolved group or fail rather than guessing an alias."""
        for group in self.groups:
            if group.group == group_name:
                return group
        raise KeyError(
            f"Profile group {group_name!r} is not in {self.group_names}."
        )


def resolve_profile_plan(
    requirements: tuple[ProfileRequirement, ...],
    *,
    source_ids_by_group: dict[str, tuple[str, ...]],
    shared_by_group: dict[str, bool],
) -> ResolvedProfilePlan:
    """Compile source rows and scales without expanding compact profile data."""
    _validate_requirements(requirements)
    required_groups = tuple(
        requirement.schema.group for requirement in requirements
    )
    if set(source_ids_by_group) != set(required_groups):
        raise ValueError(
            "source_ids_by_group must match profile requirements exactly; "
            f"required={required_groups}, received={tuple(source_ids_by_group)}."
        )
    if set(shared_by_group) != set(required_groups):
        raise ValueError(
            "shared_by_group must match profile requirements exactly; "
            f"required={required_groups}, received={tuple(shared_by_group)}."
        )

    resolved_groups: list[ResolvedProfileGroup] = []
    for requirement in requirements:
        group_name = requirement.schema.group
        shared = shared_by_group[group_name]
        if type(shared) is not bool:
            raise TypeError(f"shared_by_group[{group_name!r}] must be bool.")
        source_ids = source_ids_by_group[group_name]
        num_targets = len(requirement.targets)
        expected_sources = 1 if shared else num_targets
        if len(source_ids) != expected_sources:
            raise ValueError(
                f"Profile group {group_name!r} contains {len(source_ids)} "
                f"source rows, expected {expected_sources}."
            )

        # These static vectors map N_target concrete consumers to P_group rows.
        source_rows = (
            np.zeros((num_targets,), dtype=np.int32)
            if shared
            else np.arange(num_targets, dtype=np.int32)
        )
        resolved_groups.append(
            ResolvedProfileGroup(
                requirement=requirement,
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


def validate_profile_requirements(
    requirements: tuple[ProfileRequirement, ...],
) -> None:
    """Validate the pure build-layer request before any dataset I/O."""
    _validate_requirements(requirements)


def _validate_requirements(requirements: tuple[ProfileRequirement, ...]) -> None:
    if not isinstance(requirements, tuple) or not requirements:
        raise TypeError("profile_requirements must be a non-empty tuple.")
    if any(not isinstance(item, ProfileRequirement) for item in requirements):
        raise TypeError(
            "profile_requirements must contain only ProfileRequirement values."
        )
    group_names = tuple(item.schema.group for item in requirements)
    if len(set(group_names)) != len(group_names):
        raise ValueError(
            f"profile_requirements contains duplicate groups: {group_names}."
        )


def _readonly_vector(
    values: np.ndarray,
    dtype: np.dtype,
    size: int,
    field_name: str,
) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype != dtype or array.shape != (size,):
        raise ValueError(
            f"ResolvedProfileGroup.{field_name} must have dtype {dtype.name} "
            f"and shape {(size,)}, got {array.dtype} {array.shape}."
        )
    readonly = np.array(array, dtype=dtype, copy=True)
    readonly.setflags(write=False)
    return readonly


def require_exact_name(value: object, context: str) -> str:
    """Require a non-empty string without implicit trimming or coercion."""
    if not isinstance(value, str) or not value:
        raise TypeError(f"{context} must be a non-empty string.")
    if value != value.strip():
        raise ValueError(f"{context} must not contain surrounding whitespace.")
    return value
