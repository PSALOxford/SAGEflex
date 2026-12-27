from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import jax
import pytest

import sageflex.data.profile_cache as profile_cache_module
import pandas as pd
from sageflex.examples.datasets import realistic_default
from sageflex.data.verification import verify_data_package


@pytest.fixture(scope="module", autouse=True)
def release_jax_compilation_caches() -> Iterator[None]:
    """Release unrelated compiled test configurations between modules."""
    yield
    jax.clear_caches()


def _create_verified_data_package(
    destination: Path,
    *,
    config: Any | None = None,
    episode_hours: int = 24,
    interval_minutes: int = 15,
    episode_count: int = 8,
) -> Path:
    """Create test data through the same lifecycle required of users."""
    destination.mkdir(parents=True, exist_ok=True)
    steps = episode_count * episode_hours * 60 // interval_minutes
    assert interval_minutes == 15
    for group in ("agent", "solar", "heat_pump", "demand"):
        frame = pd.read_csv(realistic_default() / f"{group}.csv")
        rows = frame[frame.time_idx < steps]
        rows.to_csv(destination / f"{group}.csv", index=False)
        if group == "demand":
            network = rows.rename(columns={"device_id": "network_profile_id"})
            for level in ("distribution", "transmission"):
                network.to_csv(destination / f"{level}_demand.csv", index=False)
    verify_data_package(
        destination, config=config, interval_seconds=900, independent_segment_seconds=86400,
        print_fn=lambda _: None,
    )
    return destination


@pytest.fixture(scope="session", autouse=True)
def isolated_profile_user_cache(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Path]:
    """Keep persistent-cache tests isolated from the developer's real cache."""
    cache_home = tmp_path_factory.mktemp("sageflex-user-cache")
    original_user_cache_path = profile_cache_module.user_cache_path
    profile_cache_module.user_cache_path = lambda *args, **kwargs: cache_home
    yield cache_home
    profile_cache_module.user_cache_path = original_user_cache_path


@pytest.fixture(scope="session", autouse=True)
def verified_profile_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Provide one reusable initialized and verified profile package."""
    return _create_verified_data_package(
        tmp_path_factory.mktemp("verified-profile-data") / "profiles"
    )


@pytest.fixture
def create_verified_data_package() -> Callable[..., Path]:
    """Create an isolated verified package for tests with their own config root."""
    return _create_verified_data_package
