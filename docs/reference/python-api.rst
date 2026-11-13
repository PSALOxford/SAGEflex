Public Python API
=================

The top-level package provides a small set of supported functions:

.. code-block:: python

   import sageflex

The functions below load their main dependencies when called. Training and
evaluation write the same files as the CLI. Their return dataclasses are
provisional. Use the run directory as the persistent experiment record.

Return annotations expose the existing result objects to IDEs and type
checkers without importing JAX at package import time. ``load_config`` remains
algorithm-specific, so its result is annotated ``Any`` rather than hiding
custom configuration fields behind a single built-in schema.

.. autofunction:: sageflex.load_config

.. autofunction:: sageflex.build_experiment

``build_experiment`` is a context manager. Use purpose ``"training"`` or
``"evaluation"``; closing the context closes its episode provider.

.. autofunction:: sageflex.build_environment

Direct construction does not create or own an episode provider. Prefer
``build_experiment`` outside focused environment tests.

.. autofunction:: sageflex.train

.. autofunction:: sageflex.evaluate

.. autofunction:: sageflex.plot_dispatch

.. autofunction:: sageflex.plot_dispatches

.. autofunction:: sageflex.sweep

Policy animations
-----------------

The provisional visualization API works with saved runs or recorded traces.
See :doc:`../evaluation` for replay and sign conventions.

.. autofunction:: sageflex.evaluation.runs.animate_run

.. autofunction:: sageflex.viz_tools.animation.animate_rollout

.. autoclass:: sageflex.viz_tools.animation.AnimationTopology

Only names exported from ``sageflex.__all__`` are part of this top-level public
surface. Internal learner buffers, factories, cache objects, and solver states
are intentionally absent.

Domain errors
-------------

Errors raised for SAGEflex-specific workflow restrictions live in the
``sageflex.data.scenario`` module rather than reusing operating-system exception
types.

.. autoclass:: sageflex.data.scenario.SAGEflexError

.. autoclass:: sageflex.data.scenario.DatasetSplitAccessError

Standalone power flow
---------------------

These provisional models do not require an RL environment or dataset. See
:doc:`../how-to/solve-power-flow` for an executable example and
:doc:`networks` for units, load signs, array order, and solver-state semantics.

.. autoclass:: sageflex.networks.DistributionNetwork
   :members: available_networks, create, solve_pf

.. autoclass:: sageflex.networks.TransmissionNetwork
   :members: create, from_pandapower, from_ppc, specified_power, solve_pf

.. autoclass:: sageflex.networks.TransmissionDistributionNetwork
   :members: create, solve_pf

.. autoclass:: sageflex.networks.PowerFlowResult
