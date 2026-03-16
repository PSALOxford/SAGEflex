"Types for incoming data"

from typing import NamedTuple
import jax.numpy as jnp

class PriceProfile(NamedTuple):
    import_price: jnp.ndarray
    export_price: jnp.ndarray
