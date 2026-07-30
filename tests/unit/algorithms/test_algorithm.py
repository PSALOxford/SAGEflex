from sageflex.algorithms.algorithm import Algorithm
from sageflex.algorithms.callback.train_callback import Callbacks, TrainCallback


class _NoopCallback(TrainCallback):
    def on_training_start(self, s): pass
    def on_training_end(self, s): pass
    def on_iteration_start(self, s): pass
    def on_iteration_end(self, s, m): pass


class _ConcreteAlgorithm(Algorithm):
    def initialise(self): pass
    def _training_iteration(self, state): pass


def test_algorithm_init_none_callbacks_creates_empty_callbacks():
    algo = _ConcreteAlgorithm(config={}, callbacks=None)
    assert isinstance(algo.callbacks, Callbacks)
    assert len(algo.callbacks.callbacks) == 0


def test_algorithm_init_single_callback_wrapped_in_composite():
    cb = _NoopCallback()
    algo = _ConcreteAlgorithm(config={}, callbacks=cb)
    assert isinstance(algo.callbacks, Callbacks)
    assert len(algo.callbacks.callbacks) == 1


def test_algorithm_init_list_of_callbacks():
    cbs = [_NoopCallback(), _NoopCallback()]
    algo = _ConcreteAlgorithm(config={}, callbacks=cbs)
    assert isinstance(algo.callbacks, Callbacks)
    assert len(algo.callbacks.callbacks) == 2


def test_algorithm_init_callbacks_instance_is_wrapped_because_callbacks_is_a_train_callback():
    # Callbacks extends TrainCallback, so it is treated as a single callback
    # and wrapped in a new Callbacks composite.
    cbs = Callbacks(_NoopCallback())
    algo = _ConcreteAlgorithm(config={}, callbacks=cbs)
    assert isinstance(algo.callbacks, Callbacks)
    assert len(algo.callbacks.callbacks) == 1
    assert algo.callbacks.callbacks[0] is cbs


def test_algorithm_init_stores_config():
    cfg = {"NUM_UPDATES": 10}
    algo = _ConcreteAlgorithm(config=cfg)
    assert algo.config is cfg
