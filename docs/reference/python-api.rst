Python functions
================

Use :func:`sageflex.load_config` to read a configuration file. A configuration is enough to
plot a network. To train a policy, first prepare and verify the profiles.
Use the run directory returned by :doc:`train` to evaluate or replay it.

Projects and datasets
---------------------

.. autofunction:: sageflex.init_project

   .. code-block:: python

      import sageflex

      project = sageflex.init_project("my-project")
      ev_project = sageflex.init_project("my-ev-study", demo="ev_charging")

   See the :doc:`EV charging guide <../tutorials/4_customisation>` for the
   training and evaluation steps.

.. autofunction:: sageflex.download_dataset

   Use the project directory returned above to select the destination.

   .. code-block:: python

      from contextlib import chdir

      with chdir(project):
          profiles = sageflex.download_dataset("clnr-data")

   See the :ref:`available datasets <cli-datasets>` and the
   :doc:`data guide <data>` for a 24-household training example.

An installed wheel uses resources from the matching release. For offline
use, set ``SAGEFLEX_RESOURCES`` to the directory containing the archives
and their ``.sha256`` files.

Prepare data
------------

.. autofunction:: sageflex.verify_data

Load and build
--------------

.. autofunction:: sageflex.load_config

.. autofunction:: sageflex.build_experiment

.. autofunction:: sageflex.build_environment

.. autofunction:: sageflex.build_episode_provider

Train and evaluate
------------------

.. raw:: html

   <span id="sageflex.train"></span>

:doc:`sageflex.train <train>` trains a policy and saves its configuration,
checkpoints and metrics.

.. autofunction:: sageflex.evaluate

Plot results
------------

.. autofunction:: sageflex.plot_network

.. autofunction:: sageflex.plot_run_costs

.. autofunction:: sageflex.animate_run

.. autofunction:: sageflex.plot_dispatch

.. autofunction:: sageflex.plot_dispatches

Sweep
-----

.. autofunction:: sageflex.sweep

Returned objects
----------------

These result types are provisional. The saved run directory is the
persistent experiment record.

.. autoclass:: sageflex.api.ExperimentRuntime

.. autoclass:: sageflex.algorithms.api.TrainingResult

.. autoclass:: sageflex.evaluation.policy.EvaluationResult

.. autoclass:: sageflex.evaluation.policy.AggregateEvaluation

.. autoclass:: sageflex.algorithm_tools.sweeps.SweepSelection

.. autoclass:: sageflex.algorithm_tools.sweeps.SweepTestResult

Related functions
-----------------

Fixed-action baselines
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: sageflex.evaluation.policy.FixedPolicy
   :members: act, act_arrays

Custom saved-run evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: sageflex.evaluation.runs.open_evaluation_runtime

Low-memory policy recording
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: sageflex.evaluation.rollouts.scan_policy_episode

.. automethod:: sageflex.algorithms.api.Policy.act_arrays

.. automethod:: sageflex.envs.GridEnv.step_arrays_with_telemetry

Offline profile caches
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: sageflex.data.profile_cache.prepare_profile_cache

.. autofunction:: sageflex.data.profile_cache.export_profile_cache

.. autofunction:: sageflex.data.profile_cache.install_profile_cache

Dispatch display bins
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: sageflex.viz_tools.dispatch.block_mean_heatmap

* :doc:`environment-contract`: reset, step, observation and state specs.
* :doc:`networks`: standalone constructors and differentiable power-flow solves.
* :doc:`../evaluation`: training curves, dispatch animations and trace inspection.
