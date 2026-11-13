"""Shared policy networks; losses and update rules stay in each algorithm."""

from flax import linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp


def get_activation(name: str):
    """Return the selected built-in activation."""
    if name == "tanh":
        return nn.tanh
    if name == "relu":
        return nn.relu
    raise ValueError("activation must be exactly 'tanh' or 'relu'.")


class IndependentGaussianPolicy(nn.Module):
    """Diagonal-Gaussian policy used by GradMA and GradMAP.

    Observations have shape ``(..., observation_dim)``. Returns action means
    ``(..., action_dim)`` and state-independent log standard deviations
    ``(action_dim,)``. Callers own parameter batching and action sampling.
    """

    action_dim: int
    hidden_dims: tuple[int, ...]
    activation: str = "tanh"
    initial_log_std: float = -2.0

    @nn.compact
    def __call__(self, observation: jax.Array) -> tuple[jax.Array, jax.Array]:
        hidden = observation
        for width in self.hidden_dims:
            hidden = nn.Dense(
                width,
                kernel_init=orthogonal(jnp.sqrt(2.0)),
                bias_init=constant(0.0),
            )(hidden)
            hidden = get_activation(self.activation)(hidden)
        action_mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(hidden)
        log_std = self.param(
            "log_std",
            nn.initializers.constant(self.initial_log_std, dtype=jnp.float32),
            (self.action_dim,),
        )
        return action_mean, log_std
