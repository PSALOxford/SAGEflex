"""Conservative host-side float32 bounds for compiled environment math."""

from __future__ import annotations

import math

import numpy as np


_FLOAT32_UNIT_ROUNDOFF = np.finfo(np.float32).eps / 2.0
_GPU_DIVISION_ULP_GUARD = 2


def float32_ceiling(value: float, name: str) -> np.float32:
    """Return the smallest finite float32 greater than or equal to ``value``."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.float32(value)
    if not np.isfinite(rounded):
        raise ValueError(f"{name} upper bound must remain finite in float32.")
    if float(rounded) < value:
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = np.nextafter(
                rounded,
                np.float32(np.inf),
                dtype=np.float32,
            )
    if not np.isfinite(rounded):
        raise ValueError(f"{name} upper bound must remain finite in float32.")
    return np.float32(rounded)


def float32_division_upper_bound(
    numerator: float,
    denominator: float,
    name: str,
) -> np.float32:
    """Bound one non-negative accelerator float32 division.

    CUDA fast division can differ from correctly rounded host float32 by two
    ULPs. Propagating that guard after every division covers sequential ratios.
    """
    numerator_f32 = np.float32(numerator)
    denominator_f32 = np.float32(denominator)
    if (
        not np.isfinite(numerator_f32)
        or numerator_f32 < 0.0
        or not np.isfinite(denominator_f32)
        or denominator_f32 <= 0.0
    ):
        raise ValueError(
            f"{name} requires a finite non-negative numerator and a finite "
            "positive denominator."
        )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        upper_bound = np.divide(
            numerator_f32,
            denominator_f32,
            dtype=np.float32,
        )
    if not np.isfinite(upper_bound):
        raise ValueError(f"{name} must remain finite in float32.")
    for _ in range(_GPU_DIVISION_ULP_GUARD if upper_bound > 0.0 else 0):
        upper_bound = np.nextafter(
            upper_bound,
            np.float32(np.inf),
            dtype=np.float32,
        )
        if not np.isfinite(upper_bound):
            raise ValueError(
                f"{name} upper bound must remain finite in float32."
            )
    return np.float32(upper_bound)


def float32_reduction_upper_bound(
    values: np.ndarray,
    name: str,
) -> np.float32:
    """Bound an arbitrary-order sum of non-negative float32 magnitudes.

    A scatter or reduction may associate additions differently on CPU and GPU.
    The standard ``gamma_n`` rounding bound protects the exact sum before one
    final upward float32 rounding.
    """
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype != np.float32:
        raise TypeError(f"{name} inputs must be a one-dimensional float32 array.")
    if np.any(~np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{name} inputs must be finite and non-negative.")
    if array.size == 0 or not np.any(array):
        return np.float32(0.0)

    additions = max(int(array.size) - 1, 0)
    denominator = 1.0 - additions * _FLOAT32_UNIT_ROUNDOFF
    if denominator <= 0.0:
        raise ValueError(f"{name} contains too many float32 summands.")
    with np.errstate(over="ignore", invalid="ignore"):
        upper = float(np.sum(array, dtype=np.float64)) / denominator
        rounded = np.nextafter(
            np.float32(upper),
            np.float32(np.inf),
            dtype=np.float32,
        )
    if not np.isfinite(rounded):
        raise ValueError(f"{name} must remain finite under float32 reduction.")
    return np.float32(rounded)


def float32_product_upper_bound(
    name: str,
    *values: float,
) -> np.float32:
    """Propagate a directed upper bound through non-negative products."""
    bound = np.float32(1.0)
    for index, value in enumerate(values):
        factor = np.float32(value)
        if not np.isfinite(factor) or factor < 0.0:
            raise ValueError(
                f"{name} factor {index} must be finite and non-negative."
            )
        bound = float32_ceiling(
            float(bound) * float(factor),
            name,
        )
    return bound
