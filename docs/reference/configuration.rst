Configuration reference
=======================

A training configuration is an editable Python dataclass. Get one from
``three_site_dispatch`` or load a Python dictionary with ``sageflex.load_config``.
Edit its fields, including nested device settings, before calling ``sageflex.train``.
Each run records an independent snapshot. See :doc:`../quickstart` for an
interactive example and :doc:`../how-to/configure-experiment` for project files.

Shared fields
-------------

.. autoclass:: sageflex.algorithms.config.BaseTrainingConfig
   :members:

``episode_length`` follows the current values of ``hours`` and ``dt``.

.. math::

   \text{episode\_length} = \frac{\text{hours}}{\text{dt}}.

The ratio must be an exact positive integer. ``dt`` is in hours and must equal
``manifest.time_axis.interval_seconds / 3600``.

``selection_strategy="final"`` (default) uses the last policy. With
``selection_strategy="validation"``, standard algorithms default to
``selection_criterion="reward"`` and also accept ``"constraint"``.
PRDL validation requires ``"constraint"`` and chooses it by default.
Only constraint-based validation needs ``feasibility_tolerance``.
See :doc:`../training` for the ranking and tie rules.

Algorithm fields
----------------

``hidden_dims`` is required for built-in algorithms. For example,
``hidden_dims=(128, 64, 32)`` defines three hidden layers. Actor--critic algorithms
also accept ``actor_hidden_dims`` and ``critic_hidden_dims``; each overrides the
common tuple when not ``None``. GradMA/GradMAP have no critic. See
:doc:`algorithms` for the architecture contract.

The following dataclasses are **provisional research interfaces**. Their
docstrings and signatures are generated from the implementation so defaults
remain tied to source.

IPPO
~~~~

.. autoclass:: sageflex.algorithms.ippo.TrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

MAPPO
~~~~~

.. autoclass:: sageflex.algorithms.mappo.TrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

``critic_input_mode`` accepts only ``joint_obs_plus_local`` or
``global_state_plus_local``. The actor remains decentralized in both modes.

QMIX
~~~~

.. autoclass:: sageflex.algorithms.qmix.TrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

QMIX accepts discrete actions only. Its replay, target-network, epsilon, and
multi-step-return fields belong to the algorithm rather than the common runner.
Their meanings are:

``hidden_dims``
   Ordered hidden-layer widths of each local action-value network.
``mixer_embedding_dim`` / ``mixer_hypernet_hidden_dim``
   Widths of the monotonic mixer and its state-conditioned hypernetwork.
``max_joint_actions``
   Build-time upper bound on one agent's product of action cardinalities.
``replay_capacity`` / ``replay_batch_size``
   Number of transitions retained and sampled per gradient step.
``learning_starts``
   Minimum replay population before optimization begins.
``gradient_steps_per_update``
   Bellman updates after each newly collected rollout.
``n_step``
   Number of rewards in each bootstrapped return.
``target_update_interval`` / ``target_tau``
   Target-network cadence and interpolation coefficient. ``target_tau=1`` is
   a hard copy at the selected interval.
``epsilon_start`` / ``epsilon_end`` / ``epsilon_anneal_updates``
   Linear exploration schedule in learner-update units. The two probabilities
   can increase, decrease or stay equal.
``evaluation_epsilon``
   Epsilon used only when evaluation requests stochastic actions; deterministic
   evaluation remains greedy.

GradMA
~~~~~~

.. autoclass:: sageflex.algorithms.gradma.TrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

.. autoclass:: sageflex.algorithms.gradma.PrimalDualTrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

Every GradMA learner update differentiates one complete episode batch and makes
one policy update. For ``prdl-gradma``,
``policy_updates_per_dual_update`` therefore counts fresh environment gradients,
not cheap optimizer epochs.

GradMAP
~~~~~~~

.. autoclass:: sageflex.algorithms.gradmap.TrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

.. autoclass:: sageflex.algorithms.gradmap.PrimalDualTrainingConfig
   :members:
   :inherited-members: BaseTrainingConfig

Every GradMAP learner update differentiates one complete episode batch once,
then performs ``proximal_updates`` policy updates using that cached action
gradient. Set ``proximal_adjustment_factor=1.0`` to keep the proximal
coefficient fixed. Larger factors allow it to adapt. See :doc:`algorithms`
for the surrogate and trust-region semantics.

Both learners accept ``episode_batch_size``: complete episodes consumed by one
learner update. ``None`` uses ``num_parallel_envs``. An explicit value must be a
positive integer multiple of ``num_parallel_envs``. Smaller parallel groups
accumulate gradients before each optimizer step; they do not increase the
number of policy, proximal or dual updates. See :doc:`algorithms` for the
normalization and memory costs.

Primal-dual variants use distinct algorithm names (``prdl-ippo``,
``prdl-mappo``, ``prdl-qmix``, ``prdl-gradma``, and ``prdl-gradmap``) and their corresponding
``PrimalDualTrainingConfig``. They add projected dual-ascent fields; they do
not turn empirical constraint performance into a formal safety guarantee.

Only the fields that differ from the corresponding standard learner are shown
below; all common and learner-specific fields above still apply.

.. list-table:: Primal-dual fields
   :header-rows: 1

   * - Algorithm
     - ``dual_updates``
     - ``policy_updates_per_dual_update``
     - ``dual_learning_rates``
   * - ``prdl-ippo``
     - ``int = 40``
     - ``int = 30``
     - ``dict[str, float] = {}``
   * - ``prdl-mappo``
     - ``int = 40``
     - ``int = 30``
     - ``dict[str, float] = {}``
   * - ``prdl-qmix``
     - ``int = 20``
     - ``int = 25``
     - ``dict[str, float] = {}``
   * - ``prdl-gradma``
     - ``int = 20``
     - ``int = 60``
     - ``dict[str, float] = {}``
   * - ``prdl-gradmap``
     - ``int = 20``
     - ``int = 10``
     - ``dict[str, float] = {}``

Standard algorithms use fixed ``constraint_penalties``. In the ``prdl-``
variants, ``dual_learning_rates`` maps constraint names to projected
dual-ascent learning rates. These training equations are independent of
``selection_criterion``. Environments report solver convergence separately
through status, termination, telemetry and evaluation solver KPIs.

Structured fields
-----------------

``agent_configs``
   Ordered logical agents. Each entry has a unique ``agent_name``, optional
   meter placement, and an ordered ``devices`` list. Device-specific fields
   are listed in :doc:`devices` and demonstrated by maintained configs.

``profile_assignments``
   Static assignment policy with separate ``agents``, ``devices``, and
   ``network`` ownership plus ``assignment_seed``. Modes are ``shared``,
   ``unique``, or ``sample_with_replacement``. See :doc:`data`.

``environment_options``
   Environment-specific build arguments. Common ``hours`` and ``dt`` stay at
   the top level. Use the relevant environment config as the source of truth
   rather than copying keys across environments.

``agent_parameter_groups``
   Optional mapping from agent name to a non-empty sharing label. Unlisted
   agents keep independent parameters. A shared group is legal only when
   observation shape/dtype, action shape/dtype/cardinalities, and network
   architecture are compatible; device type itself is not the grouping key.

Static versus runtime values
----------------------------

Config, shapes, action cardinalities, device batches, profile assignments, and
network topology are resolved before JIT and remain static. State, actions,
profile rows, rewards, costs, constraints, and PRNG keys are runtime arrays.
Changing a static shape normally triggers a new compilation.

.. toctree::
   :hidden:
   :maxdepth: 1

   ../how-to/configure-experiment
   ../how-to/lifecycle
