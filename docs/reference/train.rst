sageflex.train
==============

.. autofunction:: sageflex.train

Evaluate a saved policy
-----------------------

Use the directory returned by training. :func:`sageflex.evaluate` reads
the selected policy and runs it on the test split. Training does not use
these episodes to select a checkpoint.

.. code-block:: python

    evaluation = sageflex.evaluate(training.run_directory)

See :doc:`../quickstart` for data setup and :doc:`../evaluation` for plots.

Training loop
-------------

The host loads the verified profiles and fits normalisation on the
training split. JAX compiles the numerical update. At each time step the
policy chooses actions, devices update their states and the environment
computes network quantities. These determine costs, constraint violations
and the next observation.

.. figure:: /_static/paper/training-flow.svg
   :class: sf-paper
   :width: 100%
   :alt: JAX runs policy and environment steps inside the learner update. The host saves checkpoints and validates at configured intervals.

   The outer loop repeats learner updates. The inner loop advances
   the simulation. The final test evaluation is a separate call.

See also
--------

* :func:`sageflex.load_config` — load an experiment from a Python file.
* :doc:`checkpoints` — resume from a saved checkpoint.
* :doc:`run-artifacts` — find the saved metrics, policies and configuration.
