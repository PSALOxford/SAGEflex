"""Tests for episode provider classes."""

from __future__ import annotations

import numpy as np
import pytest
import jax.numpy as jnp
from pathlib import Path

from sageflex.data.providers import (
    BaseEpisodeProvider,
    GrainEpisodeProvider,
    InMemoryEpisodeProvider,
)


def _provider(
    num_devices: int = 4, episode_length: int = 24, data_size: int = 7
) -> InMemoryEpisodeProvider:
    return InMemoryEpisodeProvider(
        data_path=Path("src/sageflex/data/envs"),
        num_devices=num_devices,
        episode_length=episode_length,
        episodes_per_batch=1,
        data_size=data_size,
    )


def test_base_and_in_memory_provider_class_relationships():
    provider = _provider()
    assert isinstance(provider, BaseEpisodeProvider)


def test_base_and_grain_provider_class_relationships():
    grain = GrainEpisodeProvider()
    assert isinstance(grain, BaseEpisodeProvider)


def test_interp_profile_resamples_requested_axis_length():
    provider = _provider(episode_length=5)
    raw = np.array([[0.0, 10.0, 20.0], [5.0, 15.0, 25.0]], dtype=np.float32)

    out = provider._interp_profile(raw, axis=1)

    assert out.shape == (2, 5)
    np.testing.assert_allclose(np.asarray(out[:, 0]), raw[:, 0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(out[:, -1]), raw[:, -1], atol=1e-6)


def test_generate_price_profile_real_shape_and_device_repeat():
    provider = _provider(num_devices=3, episode_length=24, data_size=6)

    import_price, export_price = provider.generate_price_profile_real()

    assert import_price.shape == (6, 3, 24)
    assert export_price.shape == (6, 3, 24)

    # Price is repeated across devices by construction
    np.testing.assert_allclose(
        np.asarray(import_price[:, 0, :]),
        np.asarray(import_price[:, 1, :]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(import_price[:, 0, :]),
        np.asarray(import_price[:, 2, :]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(export_price[:, 0, :]),
        np.asarray(export_price[:, 1, :]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(export_price[:, 1, :]),
        np.asarray(export_price[:, 2, :]),
        atol=1e-6,
    )


@pytest.mark.parametrize("max_factor", [1.3])
def test_generate_solar_profile_real_shape_nonnegative_and_scaled(max_factor):
    provider = _provider(num_devices=3, episode_length=24, data_size=8)
    max_power = jnp.asarray([2.0, 4.0, 6.0], dtype=jnp.float32)
    solar_scaler = jnp.asarray([0.5, 1.0, 1.5], dtype=jnp.float32)

    solar = provider.generate_solar_profile_real(max_power, solar_scaler)

    assert solar.shape == (8, 3, 24)
    assert np.isfinite(np.asarray(solar)).all()
    assert (np.asarray(solar) >= 0.0).all()

    # The post-scale random factor is in [0.7, 1.3], so profile max should be bounded.
    per_device_upper = np.asarray(max_power * solar_scaler * max_factor)
    per_device_observed = np.asarray(solar).max(axis=(0, 2))
    assert np.all(per_device_observed <= per_device_upper + 1e-5)


def test_generate_demand_profile_simple_shape_and_determinism():
    # generate_demand_profile_simple is stochastic, check the fixed seed gives deterministic output
    provider_a = _provider(num_devices=2, episode_length=12, data_size=5)
    provider_b = _provider(num_devices=2, episode_length=12, data_size=5)

    import_price = jnp.ones((5, 2, 12), dtype=jnp.float32)
    solar_profile = jnp.ones((5, 2, 12), dtype=jnp.float32) * 3.0

    out_a = provider_a.generate_demand_profile_simple(import_price, solar_profile)
    out_b = provider_b.generate_demand_profile_simple(import_price, solar_profile)

    assert out_a.shape == (5, 2, 12)
    np.testing.assert_allclose(np.asarray(out_a), np.asarray(out_b), atol=1e-6)


def test_generate_outdoor_temperature_profile_real_shape_and_dtype():
    provider = _provider(num_devices=4, episode_length=24, data_size=6)

    temp = provider.generate_outdoor_temperature_profile_real()

    assert temp.shape == (6, 4, 24)
    assert temp.dtype == jnp.float32
    assert np.isfinite(np.asarray(temp)).all()


def test_generate_outdoor_temperature_profile_oxford_shape_dtype_and_device_repeat():
    provider = _provider(num_devices=3, episode_length=16, data_size=5)

    temp = provider.generate_outdoor_temperature_profile_oxford()

    assert temp.shape == (5, 3, 16)
    assert temp.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(temp[:, 0, :]), np.asarray(temp[:, 2, :]), atol=1e-6
    )
