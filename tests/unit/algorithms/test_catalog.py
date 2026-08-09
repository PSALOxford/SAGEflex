"""Tests for exact built-in algorithm selection."""

import pytest

from sageflex.algorithms.catalog import ALGORITHMS, get_algorithm


def test_catalog_keys_are_the_entry_names() -> None:
    assert tuple(ALGORITHMS) == (
        "ippo",
        "mappo",
        "prdl-ippo",
        "prdl-mappo",
        "qmix",
        "prdl-qmix",
        "differentiable_hems",
    )
    assert all(name == entry.name for name, entry in ALGORITHMS.items())


def test_catalog_is_immutable_and_uses_exact_names() -> None:
    with pytest.raises(TypeError):
        ALGORITHMS["new"] = ALGORITHMS["ippo"]

    for name in ("IPPO", " ippo", "ippo ", "unknown"):
        with pytest.raises(ValueError, match="Available algorithms"):
            get_algorithm(name)
