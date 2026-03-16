from abc import ABC, abstractmethod
from typing import Any, Dict
from functools import partial

import jax
from flax.training.train_state import TrainState
from flax import struct

from .callback import Callbacks, TrainCallback


class AlgorithmState(struct.PyTreeNode):
    "State of algorithm"
    training_iteration: int
    optax_state: TrainState = struct.field(pytree_node=True)


class Algorithm(ABC):
    """Abstract base class for RL algorithms."""

    def __init__(self,
                 config: Dict[str, Any],
                 callbacks: Callbacks | list[TrainCallback] = None):
        self.config = config

        if isinstance(callbacks, TrainCallback):
            callbacks = [callbacks]

        if callbacks is None:
            self.callbacks = Callbacks()
        elif isinstance(callbacks, list):
            self.callbacks = Callbacks(*callbacks)
        else:
            self.callbacks = callbacks

    @abstractmethod
    def initialise(self) -> AlgorithmState:
        """Initialize the algorithm state."""
        pass

    @abstractmethod
    def _training_iteration(self,
                            algorithm_state: AlgorithmState) -> tuple[AlgorithmState, dict]:
        """Perform a single training iteration. """
        pass

    def train(self) -> tuple[AlgorithmState, dict]:
        algorithm_state = self.initialise()

        self.callbacks.on_training_start(algorithm_state)

        @jax.jit
        def _train_step_with_cbs(algorithm_state, _):
            self.callbacks.on_iteration_start(algorithm_state)
            algorithm_state, metrics = self._training_iteration(algorithm_state)
            self.callbacks.on_iteration_end(algorithm_state, metrics)
            return algorithm_state, metrics

        algorithm_state, metrics = jax.lax.scan(
            _train_step_with_cbs,
            algorithm_state,
            None,
            length=self.config["NUM_UPDATES"],
        )

        self.callbacks.on_training_end(algorithm_state)

        return algorithm_state, metrics
