"Generate sample price and solar profiles"

import jax.numpy as jnp
import numpy as np

from ..types.data import PriceProfile


def price_profile(dt: float) -> PriceProfile:
    "Generates price profile as a tuple of import and export profile"

    # fmt: off
    import_price = jnp.array([
        0.2, 0.2, 0.2, 0.2, 0.2, 0.2,
        0.6, 0.6, 0.9, 0.6, 0.6, 0.2,
        0.2, 0.2, 0.2, 0.2, 0.6, 0.6,
        0.9, 0.6, 0.6, 0.2, 0.2, 0.2
    ])
    # fmt: on
    import_price = jnp.repeat(import_price, int(round(1 / dt)))
    return PriceProfile(import_price=import_price, export_price=import_price / 2)


def solar_profile(dt: float, num_agents: int) -> jnp.ndarray:
    "Generates solar profile"

    # fmt: off
    _profile = jnp.array([
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
          1,   2, 3.5,   5,   7,  10,
         11,11.5,  11,  10,   7,   5,
          3,   2,   1, 0.0, 0.0, 0.0,
    ]) / 3
    # fmt: on
    _profile = jnp.repeat(_profile, int(round(1 / dt)))
    return _profile.reshape(1, -1).repeat(num_agents, axis=0)


def demand_profile(import_price: jnp.ndarray, num_agents: int) -> jnp.ndarray:
    "Generates demand profile"
    _profile = import_price * 4
    return _profile.reshape(1, -1).repeat(num_agents, axis=0)

