# SAGEflex research architecture roadmap

**Status:** repository architecture implementation and verification complete;
the first versioned release is a normal pending maintainer launch
**Last reviewed:** 2026-08-02
**Target:** a widely adopted, research-first JAX platform for multi-agent grid-flexibility experiments

## Executive decision

SAGEflex should not become an enterprise framework. It should become a small,
fast, well-explained research platform with a stable outer shell and a hackable
JAX core.

The current typed-device execution model, exact-size JAX batches, compact
profile data, and composable environment logic are the right foundations. The
next architecture phase should protect those strengths while making the system
easy to enter, extend, benchmark, and reproduce.

The central architecture decision is to separate three layers:

1. **Build layer:** ordinary Python validates configs and datasets, resolves
   devices, builds exact-size batches, and selects concrete algorithms and
   network models once.
2. **JAX runtime:** fixed-shape pytrees and pure functions execute environment
   transitions and learning without file I/O, registries, string dispatch,
   host callbacks, or per-step object discovery.
3. **Experiment shell:** one runner owns training, evaluation, logging,
   checkpoints, metadata, and command-line behavior.

This gives researchers a simple public workflow without hiding the numerical
or learning code behind deep abstraction layers.

```{mermaid}
flowchart LR
    C[Python experiment config] --> B[build_experiment]
    M[Profile manifest and CSV sources] --> V[Manifest / source / cache]
    V --> G[GrainEpisodeProvider]
    R[Training / evaluation / sweep runner] --> B
    B --> X[ExperimentRuntime]
    G --> X
    X --> A[Training Learner]
    R --> P[Load evaluation Policy]
    X -->|EnvironmentMetadata| P
    X --> K[EnvState + TimeStep kernel]
    B --> E[Concrete GridEnv environment]
    E --> K
    G -->|float32 B x P_group x T batches| A
    A <--> K
    G -->|evaluation episode batch| K
    P <--> K
    K --> D[Exact-size typed device batches]
    D --> N[Build-time NetworkBlock]
    N --> K
    A --> R
    P --> R
    R --> O[Versioned local run bundle]
```

The execution order is intentionally asymmetric: configuration, discovery,
and validation happen once on the host; repeated simulation and learning stay
inside fixed JAX programs.

### Priority map

| Priority | Architectural outcome | Why it comes now |
| --- | --- | --- |
| Now | freeze correctness/performance evidence; remove import scanning and ambiguous factories | later refactors need a trustworthy baseline and a clean entry point |
| Next | own the environment `State + TimeStep` protocol; separate build/runtime; add network and scenario boundaries | these are the seams every device, task, network, algorithm, and evaluator depends on |
| Then | certify differentiable HEMS learning; unify learner/policy/runner/artifacts; add reproducible sweeps | this supports both conventional RL and gradient-through-environment research without splitting the platform |
| Last | delete legacy systems, split large modules, polish benchmarks/tutorials | structural cleanup is safer after executable contracts exist |

Architecture alone cannot guarantee ten thousand GitHub stars. It can,
however, remove the friction that prevents excellent research software from
being adopted. The architecture quality bar in this document therefore means:

- a new user reaches a meaningful result quickly;
- a researcher can find and modify the relevant equations;
- a contributor can add one concept without editing unrelated subsystems;
- a published experiment can be reconstructed from its run directory;
- performance claims are continuously measured;
- public contracts are small enough to learn and stable enough to trust.

## Scope and non-goals

This roadmap covers the package architecture, environment and algorithm
contracts, experiment runner, data boundary, reproducibility artifacts, tests,
and contributor-facing documentation.

It does **not** propose:

- microservices, remote services, or a workflow server;
- a dependency-injection framework;
- dynamic third-party plugin discovery;
- a generic computation graph or universal simulation ontology;
- a universal padded tensor for heterogeneous devices;
- hidden unit conversion, schema inference, or compatibility fallbacks;
- support for every historical internal API;
- asynchronous actor-learner infrastructure before a demonstrated research
  requirement;
- a distributed sweep scheduler before local and one-process-per-GPU execution
  becomes insufficient;
- claiming that an environment or network solver is differentiable merely
  because it is implemented with JAX;
- wrapping every numerical function in a class;
- making all algorithms share one artificial implementation template.

The platform should prefer explicit breaking changes before version 1.0 over
permanent compatibility layers.

## What should be preserved

The present branch already contains several unusually strong research-software
choices. They should be treated as architectural invariants rather than
temporary implementation details.

### Exact-size heterogeneous execution

`AgentDeviceMapping`, device batch plans, and the device catalog distinguish:

- `A`: logical agents or meters;
- `D`: all physical devices, including passive demand and solar blocks;
- `C`: controllable devices that receive policy actions.

Devices are grouped into exact-size typed batches. Static variants or different
dynamic state shapes form different batches instead of being padded into one
universal tensor. This preserves readable device equations and avoids wasted
accelerator memory and work.

### Compile-time composition

The immutable environment logic bundle allows researchers to replace action
mapping, observation construction, accounting, reward, constraints,
termination, user state, transition logic, and evaluation telemetry. These
functions are selected before tracing and become ordinary operations in the
compiled program.

This is the right type of extensibility for JAX: customization occurs at build
time, while the runtime structure remains static.

### Explicit passive and controllable physics

Non-controllable demand and solar are real devices rather than repeated fields
inside batteries or heat pumps. Import and export prices belong to the agent
meter. The environment transition has an understandable physical order:

1. step passive devices;
2. step controllable device batches;
3. aggregate device injections at agent meters;
4. step the selected network model;
5. compute observations, accounting, constraints, and termination.

### Compact, strict profile data

The compact manifest-backed data path keeps profile arrays grouped as
`float32 (B, P_group, T)`, where `P_group` is the number of retained source
profiles for that group. Sharing one profile does not expand it across all
devices. Grain is a host-side iterator, and the persistent NPY cache avoids
re-parsing large CSV files on later runs.

The absence of schema guessing, default substitution, and runtime unit
conversion is a strength for research reproducibility.

### Existing verification culture

The repository already has cross-platform CI, hundreds of unit tests,
executable tutorials, strict profile validation, and end-to-end CPU/GPU smoke
runs. The roadmap should extend this culture to API, reproducibility, and
performance regression tests rather than replacing it.

## Baseline architectural debt (recorded before Phase 0)

This section preserves the evidence that motivated the roadmap. Phase status
and acceptance evidence later in this document are the current source of truth;
some baseline problems below have already been resolved. The items are concrete
boundary problems, not general complaints about code style.

### 1. Import-time environment discovery

`src/sageflex/__init__.py` scans `envs/*.py` and imports every module. This
creates hidden import order, side effects, slow startup, and accidental
registration dependencies. Importing the package should never discover
components by walking its own filesystem.

A local cold-process audit measured approximately 4.1 seconds, 281 MiB maximum
RSS, and more than 2,100 imported modules for `import sageflex`; it pulled in
JAX, Grain, Pandas, SciPy, and Matplotlib. The exact timing is machine-specific,
but the dependency fan-out is architectural evidence, not benchmark noise.

### 2. The inherited environment contract is not the real contract

`SAGEflexBase` inherits the copied
`sageflex.jaxmarl_util.multi_agent_env.MultiAgentEnv`, but SAGEflex requires an
explicit episode data step in `reset` and `step`. Its signatures therefore do
not implement the inherited JaxMARL contract.

An incompatible base class is worse than no base class because it advertises
interoperability that does not exist. SAGEflex needs its own small environment
protocol. JaxMARL, Gymnax, Gymnasium, or PettingZoo compatibility should be
implemented as adapters and tested as such.

### 3. Environment construction has two competing systems

At the time of the audit, `src/sageflex/envs/registry.py` exposed decorator
registration and a legacy uppercase-dictionary factory.
`src/sageflex/envs/__init__.py` exposed a second
`make_training_env` path with different selection and fallback behavior.

There should be one explicit environment builder and one static name-to-builder
mapping. A static mapping is enough; SAGEflex does not need a plugin registry.

Built-in public task names should be canonical and behavior-versioned, for
example `hems-v1`. A new ID is needed when reset/step semantics change, not for
every topology, dataset, reward coefficient, or algorithm combination; those
belong in the resolved experiment and run metadata.

The current paths also disagree about canonical names: decorators store aliases
such as `DistNet-v0`, while the newer factory lowercases the requested name.
When no explicit environment is provided, an unknown network name may silently
fall back to `DistNetEnv`. Both behaviors should become strict validation
errors.

### 4. The experiment shell knows every algorithm's internals

`src/train.py`, `src/test.py`, and `src/sageflex/utils/config_loader.py` each
branch on IPPO versus primal-dual MARL. Evaluation reconstructs model-specific
networks, observations, parameters, and action selection.

As a result, adding an algorithm requires edits in several unrelated files.
Every algorithm should instead expose the small policy and training boundary
needed by the common runner.

### 5. Two algorithm architectures coexist

`src/sageflex/algorithms/algorithm.py` contains an older abstract callback
architecture, while IPPO and primal-dual MARL use standalone trainers.
`mappo.py` is currently an empty architectural promise. Dead abstractions make
the intended extension path ambiguous and should be deleted rather than kept
for hypothetical future use.

### 6. Network physics was not a first-class environment block

HEMS, distribution-network, and transmission-distribution environments are
separate environment shells whose main distinction is network stepping. The
network solver should be a build-time-selected `NetworkBlock` with a common
result contract, while device and task logic remain shared.

### 7. Configuration is mutable and weakly typed at subsystem boundaries

The shared training dataclass contains mutable dictionaries, an `object`-typed
agent config, a runtime provider, and fields that are derived and mutated after
loading. This makes it difficult to distinguish user input, validated static
configuration, and runtime objects.

### 8. Saved checkpoints are not complete experiments

The normal runner saves parameters and metric history, but a checkpoint alone
does not necessarily identify the resolved configuration, portable dataset
identity, local cache key, source revision, dependency versions, shape
signature, seeds, or evaluation protocol.

### 9. Several modules mix too many responsibilities

Approximate current sizes include:

- `env_base.py`: 1,950 lines;
- `env_blocks.py`: 1,350 lines;
- `profile_assignments.py`: 1,250 lines;
- `rollout_viz_tools.py`: 1,040 lines;
- IPPO and primal-dual trainers: roughly 840 and 960 lines.

Line count alone is not a defect, and numerical kernels should not be split
arbitrarily. The problem is that construction, validation, runtime equations,
evaluation helpers, and presentation logic are sometimes colocated. Files
should be split only along those real responsibilities.

### 10. Current and legacy data systems remain adjacent

The compact v0.3 runtime and the v0.1 preprocessing/validation/artifact system
coexist under the same data package, with duplicated example/data locations.
The normal runtime should have one obvious path. Legacy tooling should either
be moved to an explicitly named migration tool with a removal date or deleted.

### 11. Contributor documentation does not yet describe the real tree

The developer guide still presents directories and contracts from the older
data architecture. Architectural documentation must be tested for links and
updated in the same pull request as public structure changes.

### 12. Device extensibility stops at fixed physical state fields

The batch catalog can execute another device with an existing state/action
shape, but the shared environment state still names battery state of charge,
heat-pump indoor temperature, and generator previous power explicitly. A device
with genuinely new dynamic state therefore requires edits in the environment
shell, reset path, evaluator, and often visualization.

One promising target is a static tuple of typed per-batch state pytrees in
catalog order, resolved during construction. That representation is not yet an
accepted decision: current fixed `float32 (D,)` state arrays are simple and
fast, and `user_state` already supports experimental task state. A state-layout
change requires an ADR and measured prototype using a real device with a novel
physical state.

### 13. Profile requirements are hard-coded in several layers

Agent tariffs and demand, solar, and heat-pump profile units are currently
named in provider, preprocessing, environment expansion, and normalization
code. A new data-backed device therefore crosses the data and environment
packages even when the compact manifest already describes its columns.

Each built-in agent/device specification should own a small immutable
`ProfileSchema` containing canonical signal names, CSV/source units, and an
optional static scaling parameter. The provider should validate the union of
schemas selected by the resolved experiment. This remains strict and static;
it is not schema inference or a runtime registry.

### 14. Stateful evaluation must reject non-consecutive episodes

Proportional split membership is chronological: training is the earliest
prefix, validation follows it, and test is the latest suffix. Training may
shuffle only its own iterator order; validation and evaluation do not shuffle
held-out membership or traversal. Explicit split artifacts are accepted only
when they preserve these boundaries.

Two evaluation modes must be explicit:

- **independent held-out evaluation:** reset physical state for every episode;
- **chronological carry evaluation:** use contiguous source episode IDs in
  increasing order, reject gaps, and never wrap.

Reports must record evaluated source IDs and the selected reset/carry policy.

## Lessons from other research repositories

These projects are references, not templates. SAGEflex should borrow individual
decisions that match its problem instead of reproducing any repository's whole
architecture.

| Project | Useful decision | What SAGEflex should not copy |
| --- | --- | --- |
| [JAX](https://github.com/jax-ml/jax) and its [JEP process](https://docs.jax.dev/en/latest/jep/) | Transformable pure functions, explicit sharp edges, and written design proposals for important changes. | Compiler-scale internal complexity or a proposal process for ordinary refactors. |
| [Gymnax](https://github.com/RobertTLange/gymnax) | Explicit environment parameters and a functional API that composes directly with `jit`, `vmap`, and `scan`. | Forcing SAGEflex's heterogeneous multi-agent problem into a single-agent shape convention. |
| [Jumanji](https://github.com/instadeepai/jumanji) | Separate state from timestep output, expose action/observation specs, and use a small versioned environment registry. | A large catalogue taxonomy before SAGEflex has enough stable benchmark tasks to justify it. |
| [JaxMARL](https://github.com/FLAIROx/JaxMARL) | A tiny public `make` surface and familiar parallel multi-agent semantics. | Claiming interface compatibility without exact signatures, or copying its central environment `if/elif` factory as the platform grows. |
| [PureJaxRL](https://github.com/luchris429/purejaxrl) | Keep the entire hot training path in JAX and make algorithm equations easy to read in self-contained files. | Treating single-file baselines as an importable platform architecture; PureJaxRL explicitly says it is not a modular library. |
| [Stoix](https://github.com/EdanToledo/Stoix) | Abstract environment adapters, networks, logging, evaluation, and checkpoints while keeping algorithms hackable; emit statistically useful result data. | Distributed Anakin/Sebulba machinery before SAGEflex has a concrete non-JAX or multi-host research need. |
| [Mava](https://github.com/instadeepai/Mava) | Keep MARL system design and evaluation protocols explicit, and distinguish fully compiled JAX execution from host-driven environments. | Supporting a broad algorithm matrix before a smaller set of SAGEflex baselines is verified and documented. |
| [Brax](https://github.com/google/brax) | Allow multiple physics pipelines behind one environment-facing contract. | Expanding package scope faster than maintainers can keep every backend healthy. |
| [Grid2Op](https://grid2op.readthedocs.io/en/latest/grid2op.html) | Separate environment, chronics, backend, action, observation, rules, runner, and agent responsibilities. | Its mutable CPU-oriented object model inside SAGEflex's compiled step. |
| [PowerGridworld](https://github.com/NatLabRockies/PowerGridworld) | Model heterogeneous power components explicitly and let grid-level power-flow results contribute to local or global objectives. | Runtime component lookup and Python object stepping in the JAX hot path. |
| [Gym-ANM](https://github.com/robinhenry/gym-anm) | Make topology, stochastic processes, observations, and reward/task choices explicit extension axes. | Coupling all customization to subclass overrides. |
| [CityLearn](https://github.com/citylearn-project/CityLearn) | Standardize datasets, KPIs, centralized/decentralized control modes, examples, and benchmark evaluation. | A large mutable schema with extensive legacy behavior in the core runtime. |
| [SustainGym](https://github.com/chrisyeh96/sustaingym) | Use familiar external APIs and make physical constraints and distribution shift part of the benchmark definition. | Combining unrelated sustainability domains in SAGEflex merely to increase scope. |
| [MAPDN](https://github.com/Future-Power-Networks/MAPDN) | Treat active voltage control as a reproducible MARL benchmark with network-aware rewards and observations. | Bundling one environment tightly with one family of training implementations. |

The combined lesson is consistent: successful research software makes its
scientific seams obvious. It does not make every internal function generic.

## Architecture principles

### Stable shell, hackable core

The CLI, public Python entry points, config types, environment transition
contract, policy contract, result schema, and artifact layout should be stable.
The equations inside a device, network solver, reward, observation, or learning
update should remain direct and easy to modify.

### Build once, execute statically

Python may validate strings, traverse configs, group devices, choose networks,
and construct function bundles before JIT compilation. The compiled transition
must receive only arrays and static pytrees with known shapes.

### One concept, one authoritative path

There should be one environment builder, one normal data runtime, one runner,
one evaluation path, and one artifact format. Examples may be duplicated for
clarity; infrastructure contracts should not be duplicated.

### Strict boundaries instead of fallback behavior

Unknown environment names, missing signals, shape mismatches, unsupported
devices, and incompatible checkpoints should fail early with actionable
messages. Compatibility adapters must be explicit and separately tested.

### Composition before inheritance

Devices, task logic, network physics, data sources, and algorithms should be
selected as components. Environment subclasses should be reserved for cases
with genuinely different transition structure, not for choosing a network
solver or reward function.

### Performance is part of the API

The following are architecture invariants:

- no per-step filesystem access;
- no per-step string or registry dispatch;
- no Python loop over individual devices inside the compiled transition;
- no host callback in training rollouts;
- no universal device padding;
- stable pytree structure across steps;
- explicit `float32` runtime arrays unless a solver requires otherwise;
- compile time, steady-state throughput, host memory, and accelerator memory
  measured separately.

### Reproducibility is a first-class output

A run should produce a self-describing directory, not an isolated parameter
file. “Self-describing” means it identifies the exact source checkout/package
and dataset needed to rerun; it does not pretend that arbitrary Python logic is
portable without its source. Dataset identity, callable provenance, and
environment shape identity are as important as model parameters.

### Optimize the contributor's change surface

A new concept should require changes near that concept. If adding an algorithm
requires editing evaluation, artifact naming, and the CLI, the boundary is
wrong even if the code is technically modular.

## Target user experience

### Command line

Installable project scripts should replace direct execution of files under
`src/`:

```bash
sageflex train conf/hems/ippo.py
sageflex evaluate runs/2026-07-31_ippo_hems
sageflex inspect-data src/sageflex/data/envs/example_device_data
sageflex benchmark conf/hems/ippo_smoke_2node.py
```

The first two commands are the stable core. `inspect-data` and `benchmark` are
small research utilities, not a general workflow engine.

### Python

The top-level package should expose a deliberately small surface:

```python
import sageflex

config = sageflex.load_config("conf/hems/ippo.py")
training_result = sageflex.train(config)
evaluation_report = sageflex.evaluate(training_result.run_directory)
```

Environment-only research should remain equally direct:

```python
import jax
import sageflex

config = sageflex.load_config("conf/hems/ippo.py")
with sageflex.build_experiment(config, purpose="evaluation") as runtime:
    episode = runtime.episode_provider.get_episode(split="test", index=0)

    state, timestep = runtime.environment.reset(
        jax.random.PRNGKey(0),
        runtime.environment_parameters,
        episode.step(0),
    )
    # timestep.observations: dict[str, float32[O_agent]]

    next_state, next_timestep = runtime.environment.step(
        jax.random.PRNGKey(1),
        runtime.environment_parameters,
        state,
        actions,
        episode.step(1),
    )
```

`load_config` returns only immutable user intent. `build_experiment` returns an
`ExperimentRuntime` containing the resolved metadata, scenario source,
environment, and environment parameters. Runtime objects never get written
back into `ExperimentConfig`. `ExperimentRuntime` is a context manager that
owns and closes its scenario provider; the common runner uses the same cleanup
in `finally` blocks.

The exact multi-agent container may remain a name-keyed dictionary at the
public boundary and use compact stacked arrays internally. The choice must be
documented and locked by contract tests.

### Custom research logic

Users should be able to change agent parameters, task logic, or datasets in a
config without editing core files. A custom device or network model should be a
small explicit code contribution or local module. The public documentation
should show progressive levels:

1. change static agent/device parameters;
2. change reward, observation, action mapping, state, constraints, or
   termination using pure functions;
3. add one new device type;
4. add one network block;
5. add one learning algorithm.

Each level should include a small training run and a visualization or numeric
comparison that proves the customization changed behavior.

## Target component model

### 1. Validated experiment configuration

Separate user-authored configuration from built runtime objects:

```text
ExperimentConfig (immutable user intent)
    -> validate and resolve once
ResolvedExperiment (paths, names, data identities, derived dimensions)
    -> build
ExperimentRuntime (scenario source, env, params, algorithm, logger)
```

Rules:

- config dataclasses are frozen;
- mappings exposed by configs are immutable or copied during validation;
- derived values such as `num_agents` and `action_dim` are not user fields;
- providers, environments, and model parameters are never inserted into the
  user config;
- each validation error names the config path and expected contract;
- Python config files remain supported because they are readable and useful
  for research; YAML/Hydra is not required for this architecture.

### 2. SAGEflex-owned environment protocol

Define the smallest protocol that the trainers and evaluator actually use.
Conceptually:

```python
class Env(Protocol):
    def reset(self, key, episode_step) -> tuple[EnvState, TimeStep]: ...
    def reset_from_state(
        self,
        key,
        episode_step,
        init_state_arrays,
    ) -> tuple[EnvState, TimeStep]: ...
    def step(
        self,
        key,
        state,
        actions,
        next_episode_step,
    ) -> tuple[EnvState, TimeStep]: ...
    def action_spec(self) -> AgentSpecs: ...
    def observation_spec(self) -> AgentSpecs: ...
```

The ordinary `reset` path samples a validated configured state and remains
fully JIT-compatible. `reset_from_state` is an eager host boundary for explicit
research initial conditions: every leaf is exact finite `float32 (D,)`, follows
the declared physical-state field order, and lies inside construction-time
device bounds. Compiled evaluation validates such input once before tracing.

`TimeStep` should be one pytree with documented fields:

```text
observations        dict[str, float32[O_agent]] at the public boundary
global_observation float32[S] | None, stored once for CTDE algorithms
rewards             dict[str, float32[]]
first               bool[] for the reset timestep
terminated          bool[] for a task-defined episode end
truncated           bool[] for the finite scenario horizon
discount            float32[] with explicit bootstrap semantics
constraints         named float32 arrays with fixed shapes
metrics             compact training metrics only
```

The public agent-name view may be adapted to compact stacked arrays before the
learner is traced. The compiled core must not pad heterogeneous observations or
repeat the global observation once per agent.

SAGEflex episodes are synchronous: agents do not disappear independently.
Agent-specific failure remains a named physical constraint or state field.
External adapters may construct agent-keyed done dictionaries, but the core has
one scalar episode boundary. `discount` is zero after termination and after the
current finite data horizon; a future source that provides a real bootstrap
step must opt into a separately tested protocol rather than relying on a
repeated sample.

The explicit `next_episode_step` input is deliberate. Full exogenous profile
arrays stay in scan inputs rather than being copied into every environment
state carry. `EnvState` retains only the compact **current** `EpisodeStep` plus
physical and task state; it never retains `float32 (P_group, T)` histories. The
provider and runner own scenario sampling and step slicing.

The time contract for an episode with `T` actions and exogenous samples
`x_0, ..., x_{T-1}` is fixed as follows:

| Call | Current exogenous data | Supplied data | Physics, accounting, and reward | Output observation/boundary |
| --- | --- | --- | --- | --- |
| `reset(x_0)` | none | `x_0` | initialize physical/task state | `o_0` observes state and `x_0` |
| `step(s_t, a_t, x_{t+1})`, `t < T-1` | `s_t` stores `x_t` | real `x_{t+1}` | apply `a_t` using `x_t`; reward is aligned to `x_t` | next state stores `x_{t+1}` and emits `o_{t+1}` |
| final `step(s_{T-1}, a_{T-1}, x_{T-1})` | `s_{T-1}` stores `x_{T-1}` | repeated final sample as a no-bootstrap sentinel | apply the last action and reward exactly once using `x_{T-1}` | emit final post-action observation, `truncated=True`, `discount=0` |

The reset timestep has `first=True`, zero rewards, `terminated=False`,
`truncated=False`, and `discount=1`; later timesteps have `first=False`.

Task termination before the horizon sets `terminated=True`, `discount=0`, and
ends the scan through a mask/wrapper with defined final-observation behavior.
Contract tests must lock action/reward/exogenous alignment and the final-sample
rule before any environment refactor.

Core `step` never auto-resets. Auto-reset is an optional wrapper that preserves
the final timestep, so termination, truncation, and value bootstrapping remain
observable and testable.

Evaluation-only telemetry should remain on a separate method or compiled
function so large diagnostic arrays do not enter the training rollout.

Adapters may expose JaxMARL-, Gymnax-, Gymnasium-, or PettingZoo-like behavior,
but those adapters must not define the internal environment contract.

### 3. Environment construction and execution

Split the current environment base by responsibility, not by device type:

```text
envs/grid_env.py       readable state/action/obs/cost/constraint/reward/transition
envs/hems.py           copper-plate experiment formulation
envs/distnet_env.py    distribution experiment formulation
envs/trans_distnet_env.py coupled experiment formulation
envs/device_catalog.py explicit device and constraint metadata
envs/env_blocks.py     coherent typed physical device implementations
envs/networks/         network blocks and numerical solvers
envs/types.py          researcher-facing state and step value types
envs/tools/            construction, validation, execution, and telemetry tools
```

This is a target responsibility map, not a mandate to create many tiny files.
For example, two closely related state helpers should stay together. A large
numerical solver may remain in one file if its equations form one coherent
unit.

The public authoring surface follows the RL problem. `GridEnv` shows state,
actions, observation, separate costs/constraints/rewards, and transition in one
readable template. Concrete subclasses add only their network physics.
`SAGEflexBase` keeps numerical helpers, reset/step, horizon semantics, and shape
validation fixed. `EnvLogic` remains as the default immutable catalogue and a
pre-1.0 compatibility bundle for recorded callbacks;
new environment work should not add another task object, registry, or dispatch
layer.

### 4. Device extension contract

Keep the existing catalog-driven typed batch design. Every device declares only
the common construction information the builder needs:

- canonical type name;
- controllable or passive phase;
- validated static config parser;
- four scalar metadata values and exact float32
  `DeviceNumericBounds(net_load_abs_kW, local_cost_abs, constraints)`, where the
  ordered constraints are
  `ConstraintNumericBounds(name, raw_violation_max, normalised_violation_max)`;
- immutable `ProfileSchema` only when the device consumes time-series data.

A passive device declares no dynamic state, action, observation row, or device
constraint. It provides one exact-size `step_batch` over its configured batch.
A controllable device additionally declares its state field and initializer,
action and constraint metadata, exact-size PyTree batch, pure batched step, and
observation function. The ADR below defines how genuinely novel controllable
state will migrate to a named exact-size state tree.

The long-term physical-state representation must let a stable new device own
novel state without editing the environment shell. Before replacing the current
simple `(D,)` arrays, prototype at least two devices with different new state
shapes and compare: a static tuple of typed batch pytrees, an extensible frozen
state structure, and the current arrays plus declared extension state. Measure
JAXPR size, compile time, peak memory, gather/scatter ergonomics, observation
access, checkpoint migration, and eager readability. Adopt the smallest option
that solves a demonstrated device need.

`ProfileSchema` declares canonical signal names, CSV/source units, optional
finite signal bounds, and at most one `scale_parameter`: the name of a target
config key such as `peak_power_kW`. Bounds express signal semantics rather than
being inferred from units. Each `ProfileTarget` resolves its own float32
`scale`, and `ResolvedProfileGroup.scales` stores the resulting
`float32 (N_target,)` vector. The source row is gathered and multiplied by that
target scale exactly once. The schema does not declare CSV aliases or unit
conversions; the manifest maps stored columns to canonical signals and must
already use accepted source units. Only a single-signal schema may name a scale
parameter, and its block contract documents the post-scale device-input unit.

The build layer gathers schemas from the selected agent/device specifications
and passes a pure tuple of requirements into the data package; the data package
never imports the environment catalog. It produces a `ResolvedProfilePlan` in
deterministic group/signal order:

```text
Episode.profiles[group][signal]            float32[P_group, T]
EpisodeStep.profiles[group][signal]        float32[P_group]
EpisodeBatch.profiles[group][signal]       float32[B, P_group, T]
BatchedEpisodeStep.profiles[group][signal] float32[B, P_group]
ResolvedProfileGroup.source_rows           int32[N_target]
ResolvedProfileGroup.scales                float32[N_target]
EnvState.profile_values[group][signal]     float32[N_target]
```

There is no padding across groups or signals, including in current environment
state. Device batch plans store the
resolved static tuple positions and integer gather rows, so JIT execution does
no string matching or schema lookup. This contract, rather than moving a unit
table between files, is what makes a new data-backed device local.

Observation and reward choices should not be embedded in the physical device
unless they are intrinsic physical outputs. Task logic consumes device results
through named state fields and mapping tools.

Adding a device must not require edits to `env_base`, every environment class,
training code, evaluation code, or visualization code.

ADR 005 activates fixed multidimensional controls without heterogeneous
padding. Agent actions are static flat vectors in configured device order, and
each compatible device plan receives an exact `(N_plan, action_dim)` batch.
The built-in blocks remain scalar. Algorithm support remains capability-based:
the bundled learners require homogeneous agent action specifications and reject
incompatible agent totals before compilation.

### 5. Network-block contract

Select the network block during environment construction. The per-step
contract should be small and numerical:

```python
class NetworkBlock(Protocol):
    meter_to_bus: Array          # int32[A]
    injection_component_abs_limit: np.float32

    def initial_state(self) -> NetworkState: ...
    def step(
        self,
        state,
        p_kW,    # float32[A], import positive
        q_kVAr,  # float32[A], import positive
    ) -> NetworkStep: ...
```

The environment aggregates `float32 (D,)` device contributions to
`float32 (A,)` meter injections before this boundary. Active power is positive
for consumption/import and negative for generation/export; reactive power uses
the same import-positive convention in kVAr. Network-block parameters own the static
`int32 (A,)` meter-to-bus mapping and topology, so neither the copper-plate nor
power-flow network has to discover agent ownership at runtime.
The finite `injection_component_abs_limit` additionally declares the largest
absolute meter and aggregate P/Q input supported by the network's own float32
arithmetic. It applies component-wise in each signal's native unit rather than
claiming that P and Q share a physical unit. Environment construction combines
device bounds with reduction-error guards and rejects unsafe configurations
before tracing.

`NetworkStep` has a small common shell: updated network state, scalar
substation P/Q, and `SolverStatus(converged: bool[], residual: float32[],
iterations: int32[])`. Its `measurements` field is a network-specific typed
pytree. A copper-plate network uses an empty measurements pytree; a distribution
network may return typed bus-voltage and line-loading arrays. The contract never
creates fake voltage or line arrays merely to make networks look homogeneous,
and it never exposes solver-specific mutable objects.

The network reports physics; the concrete environment's
`interpret_network_step` turns
measurements into network state/constraints, and `GridEnv` derives explicit
costs, constraints, and rewards. Non-convergence is never silently
replaced by a previous solution or hidden through NaN coercion. The standard
policy preserves the network's returned residual and measurements for
diagnostics, exposes an always-applicable named failure constraint, adds one
finite failure cost, terminates the episode, and marks physics-dependent
network constraints and KPIs inapplicable for that transition. It does not
cache or reuse an undeclared earlier iterate. Non-finite output is always a
failed step, and evaluation reports failure counts plus KPI applicability.

Initial networks should be:

- `CopperPlateNetwork` for HEMS/no-network experiments;
- the current JAX distribution power-flow network;
- the current transmission-distribution network when its output contract is
  aligned.

The network protocol is a construction boundary. It does not require dynamic
dispatch inside each compiled step.

### 6. Algorithm and policy contract

Keep algorithm implementations self-contained and readable. Do not force IPPO,
MAPPO, and primal-dual learning into a deep class hierarchy.

Each algorithm module or small package should expose one static definition and one
compiled learner bundle:

```python
@dataclass(frozen=True)
class AlgorithmDefinition:
    name: str
    config_class: type
    capabilities: AlgorithmCapabilities
    build_learner: Callable[[TrainingConfig, SAGEflexEnv], Learner]
    load_policy: Callable[[PolicyArtifact, EnvironmentMetadata], Policy]

@dataclass(frozen=True)
class Learner:
    initialize: Callable[[PRNGKey], LearnerState]
    update: Callable[
        [LearnerState, EpisodeBatch],
        tuple[LearnerState, TrainingMetrics],
    ]
    build_policy: Callable[[LearnerState], Policy]

class Policy(Protocol):
    def initial_state(self, batch_shape: tuple[int, ...]) -> PolicyState: ...
    def prepare_episode(
        self,
        policy_state,
        context: PolicyEpisodeContext,
    ) -> PolicyState: ...
    def reset(
        self,
        policy_state,
        episode_start,  # bool[batch]
    ) -> PolicyState: ...
    def act(
        self,
        policy_state,
        timestep,
        key,
        *,
        deterministic: bool,
    ) -> tuple[AgentActions, PolicyState, PolicyDiagnostics]: ...
```

`update` is JIT-compiled and uses `scan`/`vmap` internally for rollout,
advantage calculation, minibatches, and updates. The Python runner stays
between chunks so it can checkpoint, evaluate, report progress, and stop
cleanly without compiling an entire long experiment as one opaque call.

A loaded `Policy` owns its parameters and is built against saved
`EnvironmentMetadata`, including deterministic agent order and heterogeneous action
specs. `initial_state` returns an empty pytree for feed-forward actors and the
real recurrent carry otherwise. `prepare_episode` is a no-op for ordinary
reactive policies; rule, day-ahead, or MPC controllers may consume only the
information set declared by the benchmark, such as a fixed forecast horizon.
`reset` applies an explicit vectorized episode start mask before action
selection. `AgentActions` matches the environment's
public name-keyed action contract; a static adapter stacks it before compiled
environment execution. `PolicyDiagnostics` is a declared small pytree, not an arbitrary
logging dictionary.

The evaluator owns RNG progression and passes one consumed key per `act` call;
the policy has no hidden RNG state. Deterministic versus stochastic action
selection is explicit. The timestep exposes the single global observation for
algorithms that declare a centralized actor input, while ordinary decentralized
actors consume only their local observation. Evaluation therefore loads the
policy through the saved algorithm definition instead of reconstructing
algorithm-specific networks in `test.py`.

`PolicyArtifact` is the inference-only schema under `policies/`; it is not the
resumable learner checkpoint schema. Restoring a resume checkpoint first
rebuilds the algorithm's `LearnerState`, after which `Learner.build_policy`
creates or exports the policy. The evaluator never guesses which checkpoint
kind it was given.

`AlgorithmCapabilities` declares supported observation/action shape families,
centralized inputs, recurrence, and discrete/continuous control. `build_learner` checks
those claims against `EnvironmentMetadata` before JIT compilation and reports every
offending agent and exact shape. Bundled algorithms that currently require
homogeneous agent observation/action dimensions must say so explicitly rather
than failing later during stacking or tracing.

A small explicit mapping is sufficient:

```python
ALGORITHMS = {
    "ippo": IPPO,
    "mappo": MAPPO,
    "prdl-ippo": PRDL_IPPO,
    "prdl-mappo": PRDL_MAPPO,
}
```

This is not a third-party plugin system. Local research code can pass an
`AlgorithmDefinition` directly without registration.

Shared utilities should be limited to exact execution layouts, masking,
time-indexing, distributions, checkpoint encoding, and standard metric types.
Networks, rollout, advantages, losses, and updates remain visible in each
research algorithm. Some duplication is acceptable when it makes the update
equation easier to inspect and modify.

### 7. Differentiable environment and learning contract

The core must support algorithms that differentiate through environment
rollouts, not only score-function policy-gradient algorithms. Examples include
differentiable policy optimization, model-based RL, differentiable MPC, direct
trajectory optimization, primal-dual learning with differentiable constraint
violations, meta-gradients, and learning selected device or environment
parameters.

This does not require a second environment API. A fixed-shape rollout built
from the ordinary pure `reset` and `step` functions should remain inside JAX:

```python
def loss(policy_params, episode_batch):
    rollout = differentiable_rollout(policy_params, episode_batch)
    objective = -rollout.rewards.sum(dtype=jnp.float32)
    penalty = (multipliers * rollout.constraint_margins).sum(dtype=jnp.float32)
    return objective + penalty

loss_value, gradients = jax.value_and_grad(loss)(policy_params, episode_batch)
```

The learning contract therefore preserves all of the following as JAX values:

- per-agent rewards `float32 (B, A)` at each compiled step;
- named signed local constraint margins
  `float32 (B, A, K_local)` and global equivalents
  `float32 (B, K_global)`, where the sign convention is declared once per
  constraint;
- device and network state needed by subsequent differentiable transitions;
- cumulative objectives computed without conversion to Python, NumPy, or host
  callbacks.

Each task defines signed constraint margins with one convention: positive means
violated. A physical constraint instance derives its non-negative violation as
`relu(margin)`. When one agent owns several devices with the same constraint,
the established violation metric remains the sum of those instance violations,
while the agent-facing signed margin is their applicability-aware worst-case
maximum. Signed margins are never summed because safe negative slack from one
device must not cancel another device's violation. A static applicability mask
distinguishes an absent constraint from a real zero margin. Boolean violation
flags and violation frequencies are evaluation summaries, not substitutes for
either continuous value. The environment core must not apply a global
`stop_gradient`; an algorithm may choose to stop selected paths itself.

At the public boundary, rewards and constraints retain their agent names and
constraint names. The resolved compiled layout fixes those name orders and
stacks rewards as `float32 (B, A)`, local margins as
`float32 (B, A, K_local)`, and global margins as
`float32 (B, K_global)`. Certification checks every output leaf before a
learner applies its explicitly declared agent/output scalarisation.

Differentiability is a tested capability, not an implication of using JAX. A
`DifferentiabilitySignature` identifies the exact environment class and method
sources, compatibility logic when present, device kernels and static modes,
continuous action mapping, network, dtype, certified parameter domain, and
supported derivative directions. The report also records known non-smooth
operations and excluded variables. Any custom environment method, device mode,
action mapping, or parameter domain outside that signature is pending or
experimental even if it still uses the HEMS class. Discrete
topology, device IDs, integer events, data selection, and termination decisions
are not claimed to be differentiable. `relu`, `min`, `max`, and clipping may
provide JAX's defined almost-everywhere subgradient, but certification must test
meaningful interior operating points and document regions with zero or
undefined useful gradient.

The initial certification scope is deliberately narrow:

| Environment path | Certification scope | Status |
| --- | --- | --- |
| exact `HEMS-v0 + CopperPlateNetwork` differentiability signature | fixed-length action VJPs to cumulative reward and every signed continuous constraint margin; one policy integration test is reported separately | Phase 3 `action-v2` recertification; the Phase 0 baseline was `action-v1` over `BlockNetworkSimple`, and network changes never inherit it |
| exact built-in implicit distribution-network signature | action VJPs to rewards, normalized agent violations, and normalized voltage violation on IEEE-13, EULV-reduced, and IEEE-123 | `distnet-implicit/action-v1` |
| other distribution-network modes or custom blocks | no inherited differentiability claim | pending their own certification |
| transmission-distribution environment | no differentiability claim yet | pending certification |
| new device or network block | inherits no certification automatically | pending its own capability report |

For HEMS, the certification fixture must include the passive demand and solar
blocks plus representative battery, heat-pump, and generator dynamics. Episode
profiles are treated as fixed inputs. The first certificate covers finite
continuous actions to every reward/constraint output; profiles, initial state,
and static device/environment parameters remain fixed and are not certified
derivative inputs. Selected parameter derivatives require their own later
signature and tests. A separate algorithm-integration test differentiates a
small policy through `jax.lax.scan`; changing that policy does not invalidate
the environment certificate.

Network blocks expose a small build-time differentiability report with
capabilities such as action/input gradients, selected parameter gradients, and
reverse-mode support. A power-flow network may later qualify through fixed
iterations, implicit differentiation, or an explicit `custom_vjp`; a dynamic
convergence loop, non-JAX solver, host callback, silent previous-solution
fallback, or non-finite coercion cannot be certified without a declared
derivative rule and failure semantics.

Certification tests must include:

1. finite gradients at documented representative interior points;
2. reward and every continuous constraint path tested separately at a fixture
   where that path is active and expected to have a non-zero gradient;
3. agreement with central finite differences within a documented tolerance;
4. eager, `jax.jit`, and `jax.lax.scan` agreement;
5. a separately labelled end-to-end policy-parameter integration test;
6. inactive-margin, boundary, and clipping tests that document expected zero
   gradients and subgradient
   behavior;
7. failure-path tests proving that non-convergence or non-finite physics does
   not silently produce a plausible gradient.

The run metadata records the environment's certification identifier and the
actual differentiability capabilities used by the algorithm. The experiment
builder rejects a differentiable algorithm before compilation by default when
the resolved environment, device set, network, or requested derivative direction
is not certified. Researchers may explicitly opt into an uncertified local
prototype, but its run is labelled `differentiability_status: experimental`
and cannot be presented as a certified benchmark result.

Certification is versioned against the resolved transition, device catalog,
task logic, and network implementation. A material change to any of them makes
the previous report stale until its gradient suite passes again; moving HEMS
behind `CopperPlateNetwork` therefore preserves no certification merely by
claiming numerical equivalence.

### 8. Unified runner

One runner should own the experiment lifecycle:

```text
load config
    -> resolve dataset and split
    -> build environment and algorithm
    -> create run directory and metadata
    -> compile/warm up with timings
    -> train and stream metrics
    -> checkpoint
    -> evaluate using the algorithm's Policy
    -> write report and figures
```

Training and evaluation entry points may invoke different subsets, but they
must call the same underlying components. The runner should never branch on a
specific algorithm name.

The config resolver, experiment builder, and scenario source enforce split and
seed discipline; the runner merely uses that contract:

- normalization statistics are fitted on training episodes only and their
  source IDs are recorded;
- validation episodes may select checkpoints, early stopping, or
  hyperparameters, but never fit normalization;
- test episodes are used only for the final report, never for checkpoint or
  hyperparameter selection;
- independently trained policy seeds, environment/action-sampling evaluation
  seeds, training-episode order seeds, and concrete episode IDs are separate
  named fields.

When no validation split is configured, the runner reports the final training
checkpoint or a training-only selection rule; it must not substitute the test
split as validation.

`build_experiment(..., purpose="train")` exposes training and validation splits
but not test. `purpose="evaluation"` may expose test, but it loads normalization
fitted and recorded from training IDs; it never refits on evaluation data. The
same rules apply to the environment-only Python API, so bypassing the CLI cannot
silently leak held-out information.

### 9. Run artifact bundle

Use a transparent directory rather than a database or tracking service:

```text
runs/2026-07-31_153012_ippo_hems/
  config.py                  original user config, copied as text
  resolved_config.json       normalized, serializable values
  metadata.json              versions, git state, shapes, device, timings
  source.json                module/qualified-name and source hashes
  source.patch               tracked dirty diff, when present
  local_source/              referenced untracked/local modules, when needed
  dataset.json               release digest, local cache key, split IDs
  checkpoints/
    resume_<update>.msgpack  full learner and iterator state
  policies/
    final.msgpack            inference-only policy export
  metrics.jsonl              append-only training/evaluation records
  evaluations/<protocol>.json immutable aggregate and per-seed reports
  evaluation.json            latest-report convenience copy
  figures/
```

At minimum, metadata records:

- SAGEflex version and source commit;
- whether the source tree was dirty, plus the captured tracked patch;
- module, qualified name, and source hash for custom logic, devices, networks,
  and algorithms;
- Python, JAX, jaxlib, backend, and device information;
- lockfile/environment hash plus installed numerical dependency deviations;
- accelerator runtime/driver, relevant XLA flags, `jax_enable_x64`, default
  matmul precision, and PRNG implementation, excluding secrets and unrelated
  environment variables;
- all random seeds, separated by training, training-data order, evaluation action, and
  independently trained run;
- portable dataset release ID/content digest and the separate local cache key;
- normalization parameters and the training episode IDs used to fit them;
- agent/device/layout signature and array shape summary;
- exact algorithm name and algorithm-specific policy configuration;
- environment differentiability certification ID, requested derivative
  directions, and whether the run used certified or experimental mode;
- compilation and steady-state training time separately;
- checkpoint format version.

The copied config preserves config-local functions. Referenced untracked local
modules are copied selectively into `local_source/`; the runner must not archive
the entire repository or datasets. If a callable is a closure, lambda, generated
object, or otherwise cannot be tied to captured source, metadata marks the run
as non-reconstructable with the exact reason. JSON is never claimed to recreate
Python callables by itself. Ad-hoc local training may proceed with that marker;
`sageflex benchmark` and published reference-result generation fail unless both
source provenance and portable dataset identity are reconstructable.

Weights & Biases or another service may mirror these records, but local files
are authoritative and training must work without a network account.

### 10. Hyperparameter sweeps and optional experiment tracking

A sweep is a thin orchestration layer over ordinary experiments, not a second
trainer or config system. `SweepSpec` references one base `ExperimentConfig`,
declares a small search space of explicit config paths, training seeds, a
search strategy, resource limits, the explicit soft/hard constraint mode,
its cross-seed aggregation rule, and the minimum successful seed count. Every child
run resolves through `build_experiment`, runs through the common runner, and
produces a normal self-contained run directory.

```python
sweep = SweepSpec(
    base="conf/hems/ippo.py",
    parameters={
        "algorithm.learning_rate": LogUniform(1e-5, 1e-3),
        "algorithm.entropy_coefficient": Choice([0.0, 0.01, 0.03]),
    },
    train_seeds=[0, 1, 2],
    constraint_mode="soft",
    feasibility_tolerance=None,
    seed_aggregation="mean",
)
```

The initial search strategies should remain small and inspectable: grid,
random, and an adapter to one justified optimization library when needed.
Test-set metrics are inaccessible to candidate selection. Selection, pruning,
and early stopping use validation only; after the sweep is locked, the selected
configuration is retrained/evaluated under the benchmark's declared seed
protocol and test is opened only for the final report. One **candidate** is one
resolved hyperparameter assignment; each configured training seed creates one
ordinary child run. The candidate objective aggregates successful child-run
validation objectives with the declared rule. `SweepSpec` also declares the
minimum successful seed count, failed/pruned-seed treatment, and deterministic
tie-break rule.

`BenchmarkSpec` declares the final-fit data policy. The default retrains the
selected candidate on train only. A benchmark may explicitly declare
train-plus-validation final fitting and corresponding normalization refitting,
but test data never participates in fitting or normalization and is still
opened only after final fitting is complete.

JAX compilation structure must be visible to the sweep planner:

- value-only changes that preserve every pytree, array shape, dtype, and static
  branch may share a compilation group where the implementation genuinely
  supports it;
- structural changes such as agent count, device layout, episode length,
  network topology, observation/action shape, or static algorithm branches
  form separate compilation groups and recompile;
- incompatible child runs are never padded into one `vmap` merely to appear
  batched;
- the sweep summary reports compile time and steady-state time separately per
  compilation signature.

The first execution backends should be sequential local execution and one
process per GPU with explicit device assignment. Local multiprocessing may be
added when process isolation and failure reporting are tested. SLURM or another
cluster launcher should be a thin later adapter; Ray, a service database, and
distributed scheduler infrastructure are not prerequisites for useful sweeps.

A sweep owns an equally transparent parent artifact:

```text
sweeps/2026-07-31_ippo_hems/
  sweep.json                 identities, search space, seeds, objective rules
  candidates.jsonl           parameters, aggregate objective, selection status
  child_runs.jsonl           candidate/seed, run directory, status, error
  selection.json             locked validation-based choice and rationale
```

The parent locks the base config hash, source identity, portable dataset and
split identities, sampler and its RNG state, sweep ID, candidate/child-run IDs,
requested and resolved parameter values, compilation signature, resource
assignment, aggregation and tie-break rules, validation objective, pruning
reason, and failures. Resuming a sweep must not silently rerun completed child
runs or change the search sequence. An identity change rejects resume and
requires a new sweep.

Weights & Biases is an optional tracker, never the authoritative run
store. The supported modes are explicit: `disabled`, `online`, and `offline`.
Online/offline logging mirrors run and sweep IDs, resolved config, chunk-level
metrics, validation summaries, and selected small artifacts. It does not upload
datasets, checkpoints, source trees, or large figures unless the user opts in.
Logging occurs only at learner-chunk/evaluation boundaries so scalar extraction
does not introduce per-step or per-update device synchronization.

An offline run remains complete locally and may later use a command such as
`sageflex sync runs/<run> --wandb` or `sageflex sync sweeps/<sweep> --wandb`.
Repeated sync is idempotent through stored remote IDs. Offline mode requires
the optional dependency and an explicit intended entity but no credentials;
online logging and later sync also require credentials. If the selected mode's
requirements are unavailable, the command fails with a direct actionable error
and never silently changes mode.
Here idempotence means a stable remote run identity and no replay after a local
acknowledgement. A crash after remote acceptance but before that local
acknowledgement has at-least-once replay semantics; exactly-once delivery would
require a distributed transaction that W&B does not expose.
W&B Sweeps may eventually submit `SweepSpec` candidates, but SAGEflex owns the
sweep semantics, validation discipline, and local artifacts so the same
experiment works without a W&B account. Failed online logging or sync preserves
the complete local run and its pending-sync state.

### 11. Evaluation contract

Evaluation should consume a `Policy`, environment, dataset split, and seed list;
it should not import trainer internals.

Independent evaluation is the default: every held-out episode starts from its
declared initial state. Chronological carry evaluation is a separately named
mode and is valid only when the scenario source returns contiguous increasing
source IDs. It must reject gaps and wraparound rather than quietly redefining a
time sequence.

The standard report should include:

- per-episode and aggregate economic cost;
- each named local and global constraint's frequency and magnitude;
- solver convergence/failure counts, residual summaries, and the declared
  invalid-step treatment for every KPI denominator;
- terminated versus truncated counts;
- runtime and episode counts;
- mean, median, dispersion, and raw seed-level values;
- baseline-relative values only when a named baseline is available.

Every controller result records its information access: current observation
only, a specified forecast horizon/provenance, or full-episode oracle. The
evaluator constructs a filtered `PolicyEpisodeContext` at episode start and never
hands a causal learned policy hidden future data. Oracle results are labelled as
bounds and are not presented as information-matched policy comparisons.

JSON records should be suitable for statistical aggregation and RLiable- or
MARL-eval-style plotting. A single attractive rollout plot is useful for
understanding behavior, but it must not replace multi-seed numeric evaluation.

Training reward and evaluation KPIs are different contracts. Device/network
physics produces named physical quantities; task logic produces raw constraint
diagnostics and the scalar learning reward; the evaluator aggregates economic,
reliability, comfort, and safety KPIs. A reward change must not silently change
the definition of a reported benchmark metric.

### 12. Data boundary

Keep Grain entirely outside the environment kernel. The provider yields compact
episode batches; trainers transfer those arrays and slice explicit steps.

Expose a small `ScenarioSource` contract above the Grain implementation:

```text
dataset_identity                  portable release ID and content digest
cache_key                         cheap local cache-reuse identity
splits                            named train/validation/test episode IDs
get(split, index)                 -> Episode with source/time metadata
batches(split, batch_size, seed, shuffle, repeat)
                                  -> EpisodeBatchIterator[EpisodeBatch]
contiguous(split, start, count)   -> EpisodeBatch or explicit error
close()                           -> release mmap/iterator resources
```

`Episode.step(t)` returns one fixed-schema `EpisodeStep`; `EpisodeBatch.step(t)`
returns the same leaves with a leading batch dimension. Metadata retains source
episode IDs and time ranges. This makes
chronological held-out evaluation, chronological state carry, and distribution-shift
benchmarks distinct and reproducible. Real and synthetic sources may implement
the same contract; neither source performs I/O inside a compiled environment
step.

`get` and `contiguous` never clamp or wrap indices. A batch iterator freezes one
split order when created, shuffling episode IDs once when requested. It visits
every split episode before a repeat; `batch_size` may exceed split size, in
which case rows repeat only after a full cycle. Later cycles keep the same
grouping until a new iterator is created. Each yielded object is one complete
`float32 (B, P_group, T)` compact batch, and `close` deterministically releases
provider resources.

`EpisodeBatchIterator.snapshot()` returns the frozen episode order, cursor, repeat
count, and RNG metadata required for exact training resume; restoring that
snapshot must yield the same next batch. This state lives in the lightweight ID
schedule wrapper rather than attempting to serialize Grain worker threads.

The Grain implementation must batch the small ID sequence before threaded
record loading and prefetch complete batches. It must not reintroduce
per-record `MapDataset.shuffle(...).repeat()`; that previously made the default
large batch path roughly two orders of magnitude slower. This is an
implementation performance regression test, not a requirement for alternate
`ScenarioSource` implementations to depend on Grain.

Dataset identity and cache reuse are deliberately different:

- `cache_key` may use resolved paths and filesystem metadata to avoid hashing
  large files on every local run; it is a local trust/reuse key only;
- `dataset_identity` is portable and comes from a released dataset version plus
  canonical manifest/source checksums (or a DOI-backed release manifest).

Public benchmarks require a portable content identity. An unreleased local
dataset may still train through the cache key, but its run is explicitly marked
as lacking portable dataset provenance. Generated NPY cache files are never the
published source identity.

The normal runtime package should converge on four responsibilities:

```text
data/manifest.py      strict v0.2 schema and semantic validation
data/cache.py         immutable compact NPY cache construction and reuse
data/provider.py      ScenarioSource and Grain split/batch delivery
data/types.py         compact batch and metadata pytrees
```

Names may differ, but the responsibilities should be visible. The v0.1 system
should not share normal runtime factories, schemas, or fallback code.

### 13. Benchmark definition

A benchmark is more than an environment name. A small versioned
`BenchmarkSpec` is a locked preset referencing one authoritative
`ExperimentConfig` plus one fixed evaluation protocol and reference-result
version. It does not parse or duplicate topology, device, task, or data fields.
After resolution, its recorded identity includes:

- topology and network block version;
- agent/device composition and task-logic version;
- portable dataset content identity and explicit train/validation/test episode
  IDs;
- split axis and rationale: temporal generalization, unseen entities/topology,
  or named distribution shift;
- horizon and time resolution;
- observation, global observation, and action definitions;
- reward and raw constraint definitions;
- evaluation KPI definitions;
- seed list and named reference controllers or learned baselines.
- each controller's allowed information set and forecast provenance.

All splits prohibit duplicate episode IDs and overlapping raw time windows;
entity or topology disjointness is additionally enforced when that is the
claimed generalization axis. Benchmark specs belong in readable repository
files and point to ordinary SAGEflex components; they do not create a second
configuration framework.
Initial public benchmarks should include a rule-based or optimization-based
reference where one is scientifically meaningful, not only another RL result.

## Public API stability tiers

Before 1.0, label APIs by intended stability:

### Stable

- CLI command names and core arguments;
- `load_config`, `build_experiment`, `train`, and `evaluate`;
- environment `reset`/`step` and `TimeStep` fields;
- dataset manifest versioning;
- run artifact layout and metric schema;
- device and network extension contracts once documented as public.

### Provisional

- advanced environment logic hooks;
- normalization helpers;
- low-level batch-plan construction;
- solver diagnostics;
- experimental algorithms.

### Internal

- trainer rollout buffer layouts;
- compilation helpers;
- cache implementation details;
- private vectorization helpers;
- numerical solver internals.

Only stable APIs receive deprecation periods. Provisional APIs may change with
release notes. Internal APIs receive no compatibility shim.

## Change-locality budgets

These budgets are architecture tests. Exceeding one requires either a written
reason or a boundary fix.

| Extension | Expected changes | Files that must not need algorithm-specific edits |
| --- | --- | --- |
| New task logic | config or user module, tests/tutorial | device catalog, data provider, trainers, CLI |
| New passive device | one device module/catalog entry, optional manifest signal declaration, tests/docs | environment subclasses, algorithms, evaluator |
| New scalar-action controllable device | one device module/catalog entry, action/constraint metadata, tests/docs | runner, each network environment, each trainer |
| First new action shape (for example inverter P/Q) | action-layout ADR/prototype plus affected policy contract and tests | no claim of zero core changes until the new contract is accepted |
| New network block | one network module, one explicit mapping entry, contract tests | devices, algorithms, data loader |
| New algorithm | one algorithm module/package, one definition in the built-in mapping, tests/docs | train CLI, evaluator, artifact naming |
| New differentiable algorithm | one algorithm module/package plus declared derivative requirements and tests | environment core when an existing certified capability suffices |
| Certify an additional environment/network | capability report plus gradient/numerical/failure tests | unrelated algorithms, data loader, runner |
| New dataset | manifest plus CSV source files; NPY remains generated cache | Python runtime code when existing signals suffice |
| New visualization | one visualization module consuming standard telemetry | environment hot path, algorithms |
| New sweep strategy or tracker | one orchestration/logging adapter plus artifact tests | learners, environment hot path, evaluation semantics |

## Proposed package shape

The following tree communicates ownership. It is a destination, not a request
for a single directory-moving pull request.

```text
src/sageflex/
  __init__.py                 tiny, explicit public exports only
  api.py                      load_config, build_experiment, train, evaluate
  cli.py                      installable `sageflex` command
  config.py                   immutable experiment config and resolution

  envs/
    builder.py                Python-side validation and construction
    env_base.py               reset/step execution and validation tools
    types.py                  state, TimeStep, specs, telemetry contracts
    layout.py                 A/D/C maps and exact-size batch plans
    logic.py                  transition records and callback compatibility
    registry.py               small static mapping; no decorators/scan
    device_catalog.py         explicit device and constraint metadata
    env_blocks.py             coherent typed device physics blocks
    networks/
      api.py                  NetworkBlock and NetworkStep
      copper_plate.py
      distribution.py
      transmission_distribution.py
      solvers/                isolated numerical kernels
    adapters/
      jaxmarl.py              only if exact compatibility is useful
      gymnasium.py            optional host-facing adapter

  data/
    manifest.py
    cache.py
    provider.py
    types.py

  algorithms/
    api.py                    AlgorithmDefinition, Policy, TrainingResult
    registry.py               explicit static mapping
    common.py                 only truly shared math/utilities
    ippo.py
    mappo.py
    primal_dual.py

  experiments/
    runner.py
    artifacts.py
    evaluation.py
    logging.py
    sweeps.py                 thin orchestration over ordinary runs
    tracking.py               optional sinks; local artifacts stay authoritative

  viz/
    rollouts.py
    grid.py
    training.py

conf/                         readable research configurations
examples/                     short scripts, not hidden library code
benchmarks/                   reproducible performance and science baselines
docs/
tests/
```

Avoid barrel modules that import the entire package. Each `__init__.py` should
export only its documented public names.

## Migration plan

Every phase should be delivered as small pull requests with one clear purpose.
Behavior-preserving phases must compare results against a frozen baseline.

### Phase 0 — Freeze evidence and contracts

**Goal:** make later simplification measurable.

**Status:** complete and independently reviewed on 2026-07-31. The accepted
evidence includes clean-clone CPU/GPU/import records in
`benchmarks/architecture/baselines/2026-07-31-current.json`, executable shape
contracts, split-safety tests, numerical compatibility tests, and the legacy
`HEMS-v0/action-v1` differentiability certificate over `BlockNetworkSimple`.
Distribution and
transmission-distribution differentiability remain pending as planned.

Deliverables:

1. Record one CPU smoke benchmark and one GPU representative benchmark with:
   compile time, steady-state update time, environment steps/second, host
   compact bytes, accelerator batch bytes, and peak device memory.
2. Save golden shape signatures for the two-node HEMS and one network case.
3. Add contract tests for current reset/step outputs, compact profile batches,
   device ordering, passive/controllable accounting, and checkpoint evaluation.
4. Add a regression test that records the actual source episode IDs used by
   held-out and state-carry evaluation; do not bless random carry as expected
   behavior. Make independent per-episode reset the default immediately, and
   reject state carry until contiguity can be proved.
5. Add split-leakage tests: normalization fits training only, validation may
   select checkpoints, and test is inaccessible to training/model selection.
   Episode IDs and raw time windows are disjoint; entity/topology disjointness
   follows the benchmark's declared generalization axis.
6. Add a short architecture-decision template under `docs/architecture/adr/`.
7. Label current public, provisional, and internal APIs.
8. Expose signed constraint margins additively from the existing HEMS
   constraint equations. Each device instance derives its existing violation
   as `relu(margin)`; established agent violation sums remain unchanged, while
   agent signed margins use an applicability-aware worst-case maximum.
   Compatibility tests must prove that rewards, transitions, and every existing
   violation output are numerically unchanged.
9. Add the HEMS differentiability fixture and certification report. Test a
   fixed-length rollout with the exact Phase 0
   `HEMS-v0 + BlockNetworkSimple` signature containing passive demand/solar and
   representative controllable
   devices. Certify action VJPs to cumulative reward and every signed continuous
   constraint margin, and separately test one policy integration. Mark
   distribution, transmission-distribution, and all other network combinations
   as pending certification.

Acceptance:

- benchmark commands run from a clean clone;
- timings separate JIT compilation from steady-state execution;
- golden tests do not compare fragile full floating-point trajectories where
  invariants or tolerances are more appropriate;
- the HEMS certification passes finite/finite-difference, active and inactive
  path, eager/JIT/scan, boundary, and separate policy-integration gates, while
  no untested environment inherits that claim;
- the signed-margin output is additive, cannot hide a device violation through
  signed cancellation, and leaves existing reward, transition, and violation
  values unchanged;
- no other training or environment numerical behavior changes; the evaluation
  reset correction is called out as an intentional correctness change.

### Phase 1 — Create one public entry surface

**Goal:** a user can understand how to enter the package in five minutes.

**Status:** complete and independently reviewed on 2026-07-31. The package now
has dependency-light top-level functions, one strict static environment
factory, installable `sageflex train`/`sageflex evaluate` commands, and an
executable four-line Python quickstart. The temporary script wrappers used for
the Phase 1 transition were retired in Phase 6. The
clean-clone public import measured 0.0304 seconds and 14,108 KiB RSS on the
reference machine; the forbidden-dependency test remains the hard gate.

Deliverables:

1. Replace root filesystem scanning with explicit, minimal exports.
2. Consolidate the two environment factories into `build_environment` and one static
   mapping.
3. Remove decorator side effects from built-in environment registration.
4. Add the installable `sageflex train` and `sageflex evaluate` commands while
   keeping thin temporary wrappers for `src/train.py` and `src/test.py` for one
   release.
5. Add a ten-line Python quickstart and test it as documentation.

Acceptance:

- `import sageflex` does not scan files or import JAX, Grain, Pandas, SciPy, or
  Matplotlib;
- on the reference CI image, cold import is below 0.5 seconds and 80 MiB maximum
  RSS; the dependency assertion is the hard gate if timing noise is high;
- importing the package produces no warnings or stdout;
- unknown names fail with the available names and no fallback to `DistNetEnv`;
- old and new CLI paths produce equivalent smoke-run outputs during the one
  release migration window;
- documentation and Windows/macOS/Linux tests pass.

### Phase 2 — Own the environment contract

**Goal:** make the actual SAGEflex environment interface explicit and honest.

**Status:** complete and independently reviewed on 2026-07-31. The accepted
runtime is the SAGEflex-owned `(EnvState, TimeStep)` protocol with scalar
boundaries, explicit discount semantics, no auto-reset, opt-in telemetry, and
strict action/state/timestep specs. Trainers, evaluation, visualization, and
all six executable tutorials use that contract; the copied JaxMARL base and
wrapper are gone. Clean-clone CPU/GPU records are stored in
`benchmarks/architecture/baselines/2026-07-31-phase2-runtime.json`. On the
reference GPU, the 500-update run measured 10.33 seconds JIT, 31.41 seconds
steady state, 764,087.87 environment steps/second, and 120,137,216 bytes peak
device allocation, passing the five-percent regression gate.

Deliverables:

1. Define SAGEflex `EnvState`, `TimeStep`, specs, and reset/step protocol.
2. Remove inheritance from the copied incompatible `MultiAgentEnv`.
3. Move compatibility behavior into opt-in adapters.
4. Split Python build work from the compiled transition kernel.
5. Expose the grid RL problem directly through named `GridEnv` methods, while
   `SAGEflexBase` retains execution and validation tools; keep `EnvLogic` only
   as a pre-1.0 compatibility path for recorded configs.
6. Make terminated, truncated, discount, and no-auto-reset semantics explicit.
7. Lock the `x_t -> observation_t -> action_t -> reward_t -> x_{t+1}` table,
   final-sample sentinel, and bootstrap behavior in contract tests.

Acceptance:

- all trainers and evaluation consume only the new contract;
- `jax.jit`, `jax.vmap`, and `jax.lax.scan` examples are contract tests;
- all state and timestep leaves have documented dtype and shape;
- training telemetry remains compact and evaluation telemetry remains opt-in;
- representative steady-state throughput is no more than 5% slower than the
  Phase 0 baseline, or the pull request documents a justified numerical change.

### Phase 3 — Make device and network extensions local

**Goal:** adding physical models does not require another environment class.

**Status:** complete and independently reviewed on 2026-08-01. Profiles now
compile from device-owned schemas into exact immutable plans, device execution
uses catalogued exact-size batches, and HEMS/distribution/coupled grids share a
typed network result contract. The state-layout spike retained the frozen exact
tree, HEMS was recertified as `hems-copper-plate/action-v2`, and strict float32
input, reduction, normalization, and successful-output domains fail at build
time. Final verification reported 914 unit tests, all six GPU-executed tutorial
notebooks, the Sphinx build, and the independent numeric/contract/code reviews
green. Clean-worktree evidence is stored in the 2026-08-01 Phase 3 runtime and
component artifacts: the reference GPU run measured 9.91 seconds JIT, 28.69
seconds steady state, 836,528.41 environment steps/second, and 121,893,632
bytes peak allocation. It passes the Phase 0 five-percent acceptance gate and
the separate Phase 2 incremental comparison.

Deliverables:

1. Stabilize the catalog definition contract around existing exact-size batches.
2. Run a separate state-layout ADR/spike with real novel-state devices. Keep the
   current `(D,)` arrays unless the prototype justifies and benchmarks a
   replacement; this is not a prerequisite for the remaining Phase 3 work.
3. In a separate PR series, let each data-backed agent/device specification
   provide one immutable `ProfileSchema` and compile it into a static
   `ResolvedProfilePlan`; remove global hard-coded profile group/unit tables.
4. In another PR series, introduce `NetworkBlock` and `NetworkStep`.
5. Express HEMS as the copper-plate network rather than a separate transition
   architecture.
6. Move distribution and transmission-distribution network stepping behind the
   same result contract.
7. Add one intentionally small example device and one small network block as
   executable extension tests.

Acceptance:

- a new device within the accepted state and scalar-action contracts changes no
  trainer, evaluator, or network environment shell;
- a new data-backed device adds its profile schema in one authoritative place;
- a new network changes no device or algorithm code;
- device injection signs and units are stated at the network boundary;
- no network performs Python discovery during `step`;
- extracting HEMS into `CopperPlateNetwork` reruns and versions the HEMS
  differentiability certification instead of inheriting it by assumption;
- forced convergence failure and non-finite solver tests exercise the declared
  termination, penalty, diagnostic, and KPI-denominator policy;
- exact-size typed batching and no-padding memory properties remain intact;
- unsafe device, owner, local-cost, named-constraint, reactive-power, and
  network-input reductions are rejected at startup from explicit float32 bounds;
- every network declares finite successful-output bounds for substation power
  and physical measurements, and environment shells independently turn an
  out-of-domain output into the documented solver-failure path;
- each independent state, profile, and network PR reports compile time,
  steady-state throughput, host/device peak memory, and transfers against Phase
  0; no metric regresses more than 5% without a documented scientific reason.

### Phase 4 — Unify training, policy loading, and evaluation

**Goal:** algorithms are hackable modules behind one small experiment boundary.

**Status:** complete and independently reviewed on 2026-08-01. IPPO,
primal-dual MARL, and the certified direct-gradient HEMS example now implement
one static `AlgorithmDefinition`/`Learner`/`Policy` boundary; config loading,
training, and evaluation contain no algorithm-name branches. Two-update A/B
comparisons against the Phase 3 implementation were exactly equal for every
parameter, optimiser, RNG, multiplier, and metric leaf. Final verification
reported 968 unit tests, all six GPU-executed notebooks, and the Sphinx build
green. The clean-worktree 500-update GPU record measured 10.06 seconds JIT,
27.35 seconds steady state, 877,513.71 environment steps/second, and 94,372,352
bytes peak JAX allocation, passing the Phase 0 five-percent gate.

Deliverables:

1. Define `AlgorithmDefinition`, `Learner`, `LearnerState`, `Policy`, and
   `TrainingResult`.
2. Adapt IPPO and primal-dual MARL without forcing shared inheritance.
3. Implement MAPPO only when it has tests and a complete definition; otherwise
   remove the empty module until the implementation exists.
4. Replace algorithm branches in config loading, training, and evaluation with
   one explicit mapping lookup.
5. Delete the unused legacy algorithm ABC/callback path.
6. Keep temporary thin lifecycle adapters around the current loops; the common
   runner and artifact lifecycle arrive together in Phase 5 rather than through
   a throwaway checkpoint format.
7. Extend algorithm/environment capability validation so algorithms that
   require gradients through reward, constraints, actions, or selected model
   parameters fail before JIT when the resolved environment lacks the required
   certification.
8. Add one small differentiable HEMS learner example that consumes raw
   constraint margins directly; keep its mathematical update self-contained
   rather than forcing it through the PPO rollout abstraction.

Acceptance:

- adding a toy algorithm requires one implementation and one mapping definition;
- the training CLI and evaluator contain no `if algorithm == ...` branches;
- evaluation loads a saved `Policy` without reconstructing trainer internals;
- IPPO and primal-dual numerical smoke tests remain within documented
  tolerances;
- the differentiable HEMS learner obtains finite end-to-end gradients through
  the same public environment contract, and an uncertified network environment
  is rejected with its missing capability named;
- compile time, steady-state throughput, peak host/device memory, and transfer
  counts remain within 5% of Phase 0 unless an accepted change explains the
  regression;
- algorithm files remain readable in top-to-bottom research order.

### Phase 5 — Unify the runner and reproducible artifacts

**Goal:** a run directory identifies every artifact needed to understand and
rerun an experiment from the corresponding source checkout/package and dataset.

**Status:** implementation complete and independently reviewed on 2026-08-01.
The common chunked runner, recurrent-policy evaluator, versioned run bundle,
atomic resume checkpoints, strict source/data/config identities, deterministic
local sweeps, and optional W&B mirror now share one lifecycle. Final local
verification reported 1,193 unit tests, 200 experiment tests, a clean Sphinx
build, a lock-consistent locally built wheel, and installed-package import/CLI
smokes. The one-process-per-GPU smoke was also exercised, but this execution
sandbox hid CUDA from child processes; the runner correctly rejected both CPU
fallbacks instead of recording false GPU success. A real two-GPU timing record
therefore remains a hardware-side evidence item rather than an implementation
fallback.

Deliverables:

1. Introduce the common runner, versioned run directory, checkpoint schema, and
   metadata schema together.
2. Move shared lifecycle work out of trainers while leaving JIT-compiled
   `update` equations in each algorithm. Define chunk cadence in updates,
   aggregate metrics on device, and transfer once per chunk;
   checkpoint/evaluation/logging boundaries are integer chunks, with per-update
   host synchronization only in explicit debug mode.
3. Save resolved config, dataset identity, layout signature, versions, seeds,
   callable/source provenance, any tracked source patch, and compile/runtime
   measurements automatically.
4. Implement checkpoint compatibility checks against algorithm, environment,
   and shape metadata.
5. Distinguish an inference-only policy export from an atomic resumable training
   checkpoint containing learner/optimizer/dual state, all RNG streams,
   update/sample counters, schedules, normalization, and deterministic scenario
   iterator order/cursor.
6. Use one metrics JSONL schema for training and evaluation.
7. Add multi-seed evaluation and aggregation without requiring an external
   tracking service.
8. Separate independent held-out evaluation from chronological carry
   evaluation; preserve source episode IDs and reject non-contiguous carry or
   split wraparound.
9. Add `SweepSpec`, parent sweep artifacts, resumable grid/random search, and
   sequential plus one-process-per-GPU execution. Treat every candidate/seed as
   an ordinary child run and group/report child runs by JAX compilation signature.
10. Add optional W&B `disabled`/`online`/`offline` sinks and idempotent later
    sync without making W&B a source of truth or a required dependency.

Acceptance:

- evaluating a run requires its run directory, the identified compatible source
  checkout/package, and the available content-identity-matching dataset;
- incompatible checkpoints fail before model application;
- checkpoint publication uses write-then-atomic-rename, and an
  interrupt/resume test matches an uninterrupted run on the same backend within
  the algorithm's deterministic tolerance;
- two runs with identical config, portable data identity, and seed record matching
  identities and reproducible metrics within documented hardware tolerances;
- interrupted metric files remain readable up to the last complete line;
- metadata distinguishes training seeds, evaluation seeds, episode-order seeds, and
  episode IDs, and records training-only normalization provenance;
- chronological reports prove from real time ranges and manifest step size that
  every carried episode starts exactly one step after the previous episode ends;
- W&B-disabled runs retain every required artifact locally;
- sweep selection reads validation objectives only, records sampler state and
  failed/pruned child runs, resumes without duplicating completed child runs, and opens
  test data only after the selected protocol is locked;
- the same smoke sweep produces equivalent local records with W&B disabled and
  offline, and chunk-level logging introduces no per-step device-to-host sync;
- requesting a W&B mode without that mode's dependency/credential requirements
  fails explicitly; offline logging needs no credentials and can later be
  synced idempotently after authentication.

### Phase 6 — Retire legacy paths and split mixed responsibilities

**Goal:** the source tree has one obvious current architecture.

**Status:** complete and independently reviewed on 2026-08-01. Profile data is
now split into cycle-free manifest, source, cache, and provider layers; the
environment separates host construction in `builder.py` from compiled
transitions in `env_base.py`; and every standard visualization consumes one
shared rollout trace. Persistent profile artifacts live in the OS user cache,
so datasets and installed packages remain read-only. The retired v0.1 data
pipeline, duplicate datasets, script wrappers, runtime utilities, copied
visualization loops, stale tests, and stale documentation were deleted without
compatibility fallbacks.

The EPyMARL comparison now uses the same canonical profiles, fleet, constraint
coefficients, learner protocol, update cadence, and process-wall timing as
SAGEflex. Complete and timeout result contracts bind these identities and
reject incomplete, non-finite, solver-failed, stale, unsafe-pickle, or damaged
cache files. Final verification reported 1,081 passing unit tests, 452 focused
Phase 6 regressions, successful two-GPU HEMS and DistNet smoke runs, and a
successful Sphinx build with four documented non-blocking warnings. Independent
review and the final simplification audit found no remaining blocker, high, or
medium issue.

Deliverables:

1. Move the v0.1 data converter to a clearly named one-shot migration tool or
   delete it after the documented transition window.
2. Remove duplicate data/example locations and update every config/tutorial.
3. Split `profile_assignments.py` into manifest, cache, and provider responsibilities
   without changing the batch contract.
4. Split environment responsibilities into host construction, validated
   execution, typed values, and callback compatibility.
5. Split visualization modules by standard telemetry consumer, not by copied
   rollout loops.
6. Delete stale tests and docs together with the legacy code they cover.

Acceptance:

- a repository search reveals one normal dataset build/load path;
- deleted behavior has no silent fallback;
- module dependency direction is visible and cycle-free;
- all public docs reference existing files and commands;
- benchmark and numerical gates from earlier phases still pass.

### Phase 7 — Turn the architecture into an adoptable research product

**Status:** repository implementation and acceptance gates complete and
independently reviewed on 2026-08-02; the first versioned release remains the
launch-dependent deliverable. The clean detached CPU quickstart at
commit `101e78a` compiled in 2.28 seconds, ran 200 IPPO updates in 24.89
seconds, reduced the mean of its first/last five recorded training costs from
8.362 to 7.661 GBP, selected validation checkpoint 50 without reading test
data, and obtained 3.0481 GBP on two held-out test episodes. Its evaluation
policy digest matches the selected policy bytes and its run bundle contains a
valid 2325 × 600 `learning.png`.

All ten tutorials execute in reduced CI mode in 227.30 seconds with the NVIDIA
RTX PRO 5000 Blackwell exposed. This includes real customization training, HEMS
reward/raw-margin gradients, a validation-selected sweep with isolated local
artifacts, and executable network and algorithm extensions. The full CPU suite
reports 1,264 passing tests in 424.11 seconds and 82% coverage; a separate GPU
run reports 26
passing HEMS certificate/learner tests, the CLI GPU smoke completes, Sphinx
`-E` succeeds with four known non-blocking warnings, and the wheel builds,
installs into a fresh environment, imports from `site-packages`, and exposes
the expected CLI.

Tutorial 06 also passes its full four-level, 500-update-per-level run on an
NVIDIA RTX A6000 (driver 610.43.02) in 224.80 seconds. Its saved first/last-100
update mean costs fall from 14.476 to 11.536, 19.142 to 16.811, 21.305 to
18.398, and 21.255 to 18.411 GBP. This is practical end-to-end customization
evidence, not a multi-seed convergence claim.

The committed {doc}`benchmarks` evidence records CPU and GPU compile time,
throughput, host/device memory, hardware, runtime, source, data, and exact
replay commands. The {doc}`science-baselines` page is generated from three
schema-validated, clean-source GPU records sharing one commit, lockfile, and
dataset identity. Their three-seed held-out costs are 27.549373 ± 0.230003 GBP
for HEMS, 921.683852 ± 104.531726 GBP for distribution, and 931.936549 ±
93.691273 GBP for transmission-distribution. These are practical protocol
calibrations, not convergence, feasibility, safety, or differentiability
claims; all recorded constraint outcomes remain visible and only the dedicated
HEMS fixture is certified.

The `performance evidence` workflow now measures the accepted frozen
state-layout spike plus the real HEMS profile-gather and network-scan paths at
quick and acceptance sizes on relevant pull requests, `main` updates, and a
weekly schedule. Production HEMS state metadata and transfer size are recorded
separately; the timed state kernel is not presented as a production device
transition. The workflow validates exact payload scaling and callback-free
compiled paths, records compilation cost, steady-state throughput, and compiled
memory, runs an end-to-end CPU update, and retains the raw JSON for 30 days.
Pull requests interleave two clean base/head acceptance measurements and fail
only when both repeats show throughput below 75% of base or effective compiled
memory above 120%; a one-repeat crossing remains explicitly inconclusive. The
automatic CPU job also executes the full six-case agents/devices/batch matrix
once, so the manually dispatched CUDA path cannot silently rot. Every report
states whether data loading, compilation, training, and evaluation are included.

The checked-in `sageflex-hems-scaling-0.1` record from clean commit `1e6f278`
measures 20 executions per endpoint on one NVIDIA RTX A6000 with driver
610.43.02. `A=1→8` at `D=32, B=16` changes throughput from 1,076,214 to 746,171
environment steps/s; `D=4→32` at `A=1, B=16` changes it from 1,074,381 to
1,036,540; and `B=1→64` at `A=1, D=32` changes it from 40,529 to 4,244,624.
All cases use `T=32`, exact `float32 (B, P_group=1, T)` compact leaves, the real
profile gather/device aggregation/network scan, and no host callback. The
locked runtime has no installed deviations and reports a 16,829,184-byte peak
JAX allocation. Shared-runner timings remain trend evidence rather than an
unstable absolute release threshold; formal comparisons use this clean,
hardware-labelled reference procedure.

Release materials, citation metadata, changelog, templates, newcomer issue
drafts, and an explicit {doc}`releasing` checklist are ready. This roadmap task
does not create a version tag, hosted release, package-index upload, real
authenticated W&B sync, or public issue. Those remain normal explicit
maintainer actions for the formal launch; verification contains no implicit
publication step.

**Goal:** make the technical quality visible and easy to experience.

Deliverables:

1. A landing-page quickstart that trains a real small policy and shows the
   resulting behavior, not only installation commands.
2. Progressive tutorials for configs, task logic, devices, networks,
   algorithms, datasets, evaluation, and reproducibility.
3. A benchmark table with hardware, versions, compile time, throughput, memory,
   and exact command lines.
4. Reproducible baseline results for representative HEMS, distribution, and
   transmission-distribution tasks over multiple seeds.
5. `CITATION.cff`, versioned releases, a changelog, contribution templates, and
   newcomer-sized issues.
6. One architecture diagram generated from a maintained text source.
7. A differentiable HEMS tutorial showing gradients of both reward and raw
   constraint margins, with the certification boundary stated next to it.
8. A small reproducible sweep tutorial that selects on validation and optionally
   mirrors or later syncs the same local artifacts to W&B.

Acceptance:

- a clean CPU installation reaches a meaningful smoke result from one command;
- the GPU tutorial reaches a visibly improved policy in a practical time;
- every extension tutorial is executed in CI at a reduced scale;
- the differentiable tutorial checks real gradients rather than only displaying
  an API, and no pending environment is described as certified;
- the sweep tutorial runs without a W&B account, demonstrates offline capture,
  and retains the complete validation-selected local result; a separately
  marked optional authenticated section or integration test demonstrates later
  sync;
- benchmark results identify the commit and environment;
- the contributor guide accurately predicts the files touched by each common
  extension.

## Recommended pull-request sequence

Do not implement a whole phase in one pull request. The first sequence should
be deliberately small:

1. **Record architecture, performance, and HEMS gradient baselines.** Add
   documentation, contract tests, benchmark scripts, and the narrowly scoped
   HEMS differentiability report; leave every network environment uncertified.
2. **Remove import-time scanning.** Explicit exports and built-in mapping, with
   no environment runtime change.
3. **Consolidate environment construction.** One builder, remove fallback
   selection, migrate call sites.
4. **Introduce the SAGEflex transition types.** Adapt current code without yet
   moving files.
5. **Remove the incompatible JaxMARL inheritance.** Add adapter tests only if an
   adapter has an active user.
6. **Extract `NetworkBlock`.** Copper plate first, then distribution, then
   transmission-distribution.
7. **Introduce algorithm definitions and policies.** IPPO first; use them to simplify
   evaluation before adapting primal-dual MARL.
8. **Create the unified runner and run bundle.** Retire duplicate lifecycle code.
9. **Add local sweeps and optional W&B mirroring.** Reuse ordinary runs and
   validation selection; prove the fully local path first.
10. **Delete legacy algorithm and data paths.** Only after current users and docs
   have migrated.
11. **Split the largest mixed-responsibility modules.** Structure changes last,
    once boundaries are executable and tested.

This ordering avoids a cosmetic directory redesign before the contracts are
known.

## Required tests and benchmarks

### Contract tests

- public import has no discovery side effects;
- config errors identify exact paths;
- environment reset and step preserve pytree, shape, and dtype contracts;
- passive and controllable device ordering is deterministic;
- device-to-agent accounting preserves power sign and units;
- network blocks return the same named result fields;
- algorithm definitions can train, checkpoint, load a policy, and evaluate;
- differentiable algorithms declare required derivative directions, and the
  builder accepts certified HEMS combinations while rejecting pending ones;
- sweep child runs resolve through the ordinary experiment builder and cannot read
  test objectives during search;
- run metadata validates against its versioned JSON schema;
- portable dataset identities, local cache keys, and split identities survive
  round trips without being conflated.

### Numerical tests

- device equations against hand-computed cases;
- network solver results against trusted small feeders;
- accounting/reward/constraint calculations against plain NumPy examples;
- JIT and non-JIT transition agreement;
- HEMS reward and signed constraint gradients are finite and agree with finite
  differences; structurally active paths are non-zero at documented non-kink
  points, inactive paths have their expected zero gradients, and eager, JIT,
  scan, and a small policy-integration rollout agree;
- clipping/boundary and failed-physics gradient behavior is explicit;
- batch size one and representative vectorized batches;
- float32 tolerance policies documented per subsystem.

### Performance tests

Maintain two tiers:

1. a short CI guard for accidental Python/device synchronization and major
   throughput regressions;
2. a manually or scheduled GPU benchmark for compile time, steady-state
   throughput, memory, and scaling over agents, devices, and episode batches.

Every performance report must state whether data loading, compilation,
training, and evaluation are included. GPU utilization alone is not a useful
benchmark because compiled training naturally alternates between different
kernels and host work.

Sweep performance reports additionally separate compilation signatures and
must verify that experiment tracking performs no per-step or per-update host
synchronization in normal mode.

## Architectural decision records

Use a lightweight JAX-JEP-inspired process only for decisions that change a
stable contract or performance invariant. Each ADR should fit roughly one page:

```text
Title
Status: proposed | accepted | superseded
Context
Decision
Alternatives considered
Performance and migration impact
Acceptance tests
```

Examples that deserve ADRs:

- the SAGEflex environment transition contract;
- public multi-agent container representation;
- network block result contract;
- run artifact schema;
- checkpoint versioning;
- differentiability certification scope and derivative rules for a new network
  solver family;
- heterogeneous per-device action representation;
- adding an asynchronous or non-JAX execution architecture.

Renaming a private helper or splitting a file does not deserve an ADR.

## Explicit deletion and consolidation list

The exact commit may change, but the roadmap should converge on these outcomes:

| Current item | Target outcome |
| --- | --- |
| root glob-import loop | delete; explicit lazy public exports |
| decorator registration and static environment mapping | delete; configs reference the environment class directly |
| legacy uppercase `build_environment` | delete after call-site migration |
| fallback from unknown environment to `DistNetEnv` | delete; fail explicitly |
| copied incompatible `MultiAgentEnv` inheritance | delete from the core; optional adapter only |
| old algorithm ABC/callback system | delete if no live algorithm uses it |
| broken `algorithms/__main__.py` entry | replace with the package CLI or delete |
| empty `mappo.py` placeholder | implement completely or delete until needed |
| unreferenced `models/actor_critic.py` and old `types/*` models | delete after a final import/reference audit |
| duplicate unreferenced three-phase JAX power-flow implementation | retain one authoritative numerical kernel |
| algorithm-specific branches in train/test/config loader | replace with `AlgorithmDefinition` lookup |
| evaluator reconstruction of trainer networks | replace with saved policy loading contract |
| network-specific environment shells | reduce to network selection where transition structure is shared |
| mutable config fields holding providers/derived dimensions | move to resolved/runtime types |
| checkpoint-only artifact naming logic | replace with a versioned run bundle |
| v0.1 runtime-adjacent data path | isolate as migration tool or remove |
| duplicated dataset/example directories | consolidate into one documented location |
| copied files, `Zone.Identifier` streams, generated plots, and old package assets | remove from the distributable package after canonical-source audit |
| copied rollout loops across visualization utilities | centralize on standard telemetry |

After these removals, audit direct dependencies such as Distrax, Pydantic,
Gymnasium, and WandB. Keep each only when the current package imports it through
a documented feature; do not retain dependencies merely because deleted legacy
code once used them.

## Definition of done for the architecture programme

The repository architecture implementation is complete when all of the
following are true:

1. `import sageflex`, `sageflex train`, `sageflex evaluate`,
   `sageflex.load_config`, and `sageflex.build_experiment` are the obvious and
   tested entry points.
2. The core owns an honest JAX-native environment protocol and uses external
   ecosystem APIs only through adapters.
3. Devices run in exact-size typed batches and network physics is selected by a
   first-class network without per-step discovery.
4. Task logic remains replaceable through direct pure functions.
5. Algorithms expose compiled learner chunks and policy-loading entries, and
   the runner/evaluator have no algorithm-specific branches.
6. HEMS has an executable, versioned differentiability certification for
   reward and signed constraint margins; every other environment/network is
   clearly certified or pending rather than inheriting the claim from JAX.
7. Every run is a versioned, self-describing artifact with raw metrics and data
   identity.
8. Sweeps are reproducible collections of ordinary runs, select on validation,
   and remain fully functional without W&B; optional online/offline sync does
   not change experiment semantics.
9. The normal runtime has one strict data path and no legacy fallback.
10. The largest modules have been split along real responsibility boundaries,
   without fragmenting coherent numerical kernels.
11. New-device, new-network, new-algorithm, differentiable-HEMS, sweep, and
    custom-task tutorials pass in CI.
12. Numerical correctness, gradient correctness, compilation cost,
    steady-state throughput, and
    memory scaling are measured continuously.

At that point SAGEflex will have the architecture of a serious research
platform: fast enough to make JAX worthwhile, direct enough to modify during a
paper, strict enough to reproduce results, and simple enough for a new
researcher to trust.
