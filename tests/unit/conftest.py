from collections.abc import Iterator
from pathlib import Path

import pytest

import sageflex.data.profile_cache as profile_cache_module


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
