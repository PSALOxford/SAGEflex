"""Conservative host-side float32 bounds for compiled environment math."""

from __future__ import annotations


import numpy as np


_FLOAT32_UNIT_ROUNDOFF = np.finfo(np.float32).eps / 2.0
_GPU_DIVISION_ULP_GUARD = 2


def float32_ceiling(value: float, name: str) -> np.float32:
    """Return the smallest finite float32 greater than or equal to ``value``."""
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.float32(value)
    if float(rounded) < value:
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = np.nextafter(
                rounded,
                np.float32(np.inf),
                dtype=np.float32,
            )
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
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        upper_bound = np.divide(
            numerator_f32,
            denominator_f32,
            dtype=np.float32,
        )
    for _ in range(_GPU_DIVISION_ULP_GUARD if upper_bound > 0.0 else 0):
        upper_bound = np.nextafter(
            upper_bound,
            np.float32(np.inf),
            dtype=np.float32,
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
    if array.size == 0 or not np.any(array):
        return np.float32(0.0)

    additions = max(int(array.size) - 1, 0)
    denominator = 1.0 - additions * _FLOAT32_UNIT_ROUNDOFF
    with np.errstate(over="ignore", invalid="ignore"):
        upper = float(np.sum(array, dtype=np.float64)) / denominator
        rounded = np.nextafter(
            np.float32(upper),
            np.float32(np.inf),
            dtype=np.float32,
        )
    return np.float32(rounded)


def float32_product_upper_bound(
    name: str,
    *values: float,
) -> np.float32:
    """Propagate a directed upper bound through non-negative products."""
    bound = np.float32(1.0)
    for index, value in enumerate(values):
        factor = np.float32(value)
        bound = float32_ceiling(
            float(bound) * float(factor),
            name,
        )
    return bound


def _normalisation_upper_bound(
    name: str,
    numerator: float,
    *denominators: float,
) -> np.float32:
    """Bound sequential accelerator divisions used by runtime normalisation."""
    ratio = np.float32(numerator)
    for denominator in denominators:
        ratio = float32_division_upper_bound(
            float(ratio),
            denominator,
            name,
        )
    return ratio


def _float32_upper_bound(value: float, name: str) -> np.float32:
    """Round a non-negative analytical bound upward to float32."""
    if value == 0.0:
        return np.float32(0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.nextafter(
            np.float32(value),
            np.float32(np.inf),
            dtype=np.float32,
        )
    return np.float32(rounded)
