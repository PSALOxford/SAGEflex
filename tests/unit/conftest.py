from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import jax
import pytest

import sageflex.data.profile_cache as profile_cache_module
from sageflex.data.setup import initialise_data_package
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
    answers = iter(
        (
            str(episode_hours),
            str(interval_minutes),
            str(episode_count),
            "no",
            "yes",  # Accept an interpolation/repetition warning when present.
        )
    )
    initialise_data_package(
        None if config is not None else destination,
        config=config,
        input_fn=lambda _: next(answers),
        print_fn=lambda _: None,
    )
    verify_data_package(destination, config=config, print_fn=lambda _: None)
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
