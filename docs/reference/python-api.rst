Python functions
================

Start with :func:`sageflex.load_config`. A configuration is enough to
plot a network. To train a policy, first prepare and verify the profiles.
Use the run directory returned by :doc:`train` to evaluate or replay it.

Prepare data
------------

.. autofunction:: sageflex.init_data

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

These pre-1.0 result types are provisional. The saved run directory is the
persistent experiment record.

.. autoclass:: sageflex.api.ExperimentRuntime

.. autoclass:: sageflex.algorithms.api.TrainingResult

.. autoclass:: sageflex.evaluation.policy.EvaluationResult

.. autoclass:: sageflex.evaluation.policy.AggregateEvaluation

.. autoclass:: sageflex.algorithm_tools.sweeps.SweepSelection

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
