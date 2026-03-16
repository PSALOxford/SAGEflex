from abc import ABC, abstractmethod


class TrainCallback(ABC):
    """Abstract base class for training callbacks."""

    @abstractmethod
    def on_training_start(self, algorithm_state):
        """Called at the start of training."""
        pass

    @abstractmethod
    def on_training_end(self, algorithm_state):
        """Called at the end of training."""
        pass

    @abstractmethod
    def on_iteration_start(self, algorithm_state):
        """Called at the start of each training iteration."""
        pass

    @abstractmethod
    def on_iteration_end(self, algorithm_state, metrics):
        """Called at the end of each training iteration."""
        pass


class Callbacks(TrainCallback):
    """Composite callback to manage multiple callbacks."""

    def __init__(self, *callbacks):
        self.callbacks = callbacks

    def on_training_start(self, algorithm_state):
        for callback in self.callbacks:
            callback.on_training_start(algorithm_state)

    def on_training_end(self, algorithm_state):
        for callback in self.callbacks:
            callback.on_training_end(algorithm_state)

    def on_iteration_start(self, algorithm_state):
        for callback in self.callbacks:
            callback.on_iteration_start(algorithm_state)

    def on_iteration_end(self, algorithm_state, metrics):
        for callback in self.callbacks:
            callback.on_iteration_end(algorithm_state, metrics)
