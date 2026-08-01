"""Stable profile-schema contracts for dataset-backed extensions."""

from .profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ProfileTarget,
    ResolvedProfileGroup,
    ResolvedProfilePlan,
    resolve_profile_plan,
)

__all__ = (
    "ProfileRequirement",
    "ProfileSchema",
    "ProfileSignal",
    "ProfileTarget",
    "ResolvedProfileGroup",
    "ResolvedProfilePlan",
    "resolve_profile_plan",
)
