#!/usr/bin/env python3
"""Compare three JAX layouts for heterogeneous device state.

This is an architecture spike, not a second environment implementation.  It
uses the same scalar-command assumption as SAGEflex and deliberately includes
two controllable devices whose state cannot fit the current scalar ``(D,)``
fields:

* a degrading battery with two scalar states per device; and
* a stratified thermal store with three temperatures and one Boolean state per
  device.

Run each candidate in a fresh process when recording compile-time evidence::

    JAX_PLATFORMS=cpu uv run python \
      benchmarks/architecture/state_layout_spike.py typed_tuple
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import time
from typing import Any, Callable, TypeAlias

from flax import struct
from flax.core import FrozenDict, freeze
import jax
import jax.numpy as jnp
import numpy as np


Array = jax.Array
CandidateState: TypeAlias = Any
Transition: TypeAlias = Callable[
    [CandidateState, "ScalarActions"], tuple[CandidateState, Array]
]

CANDIDATES = ("typed_tuple", "frozen_tree", "arrays_plus_extensions")


@dataclass(frozen=True, slots=True)
class SpikeDimensions:
    """Static batch sizes used by every candidate."""

    batteries: int = 64
    heat_pumps: int = 64
    generators: int = 32
    degrading_batteries: int = 48
    thermal_stores: int = 40

    @property
    def devices(self) -> int:
        return sum(asdict(self).values())


DIMENSIONS = SpikeDimensions()


def _device_rows(offset: int, count: int) -> Array:
    """Return one static int32 ``(N_type,)`` row map into the ``D`` arrays."""

    return jnp.arange(offset, offset + count, dtype=jnp.int32)


BATTERY_ROWS = _device_rows(0, DIMENSIONS.batteries)
HEAT_PUMP_ROWS = _device_rows(
    DIMENSIONS.batteries,
    DIMENSIONS.heat_pumps,
)
GENERATOR_ROWS = _device_rows(
    DIMENSIONS.batteries + DIMENSIONS.heat_pumps,
    DIMENSIONS.generators,
)


@struct.dataclass
class BatteryBatchState:
    soc: Array  # float32 (N_battery,)


@struct.dataclass
class HeatPumpBatchState:
    indoor_temp_degC: Array  # float32 (N_heat_pump,)


@struct.dataclass
class GeneratorBatchState:
    previous_power: Array  # float32 (N_generator,)


@struct.dataclass
class DegradingBatteryState:
    energy_fraction: Array  # float32 (N_degrading_battery,)
    capacity_fraction: Array  # float32 (N_degrading_battery,)


@struct.dataclass
class StratifiedThermalState:
    layer_temp_degC: Array  # float32 (N_thermal_store, 3)
    compressor_on: Array  # bool (N_thermal_store,)


TypedBatchState: TypeAlias = tuple[
    BatteryBatchState,
    HeatPumpBatchState,
    GeneratorBatchState,
    DegradingBatteryState,
    StratifiedThermalState,
]


@struct.dataclass
class ArraysPlusExtensionsState:
    """Current dense fields plus named, exact-size novel device state."""

    soc: Array  # float32 (D,)
    indoor_temp: Array  # float32 (D,)
    gen_p_prev: Array  # float32 (D,)
    # Static string keys are resolved before JIT; leaves remain exact-size.
    extensions: FrozenDict[str, Any]


@struct.dataclass
class ScalarActions:
    """One float32 scalar command per controllable device."""

    battery: Array  # float32 (N_battery,)
    heat_pump: Array  # float32 (N_heat_pump,)
    generator: Array  # float32 (N_generator,)
    degrading_battery: Array  # float32 (N_degrading_battery,)
    thermal_store: Array  # float32 (N_thermal_store,)


@struct.dataclass
class LegacyCheckpoint:
    """The three dense physical fields currently stored by ``EnvState``."""

    soc: Array  # float32 (D,)
    indoor_temp: Array  # float32 (D,)
    gen_p_prev: Array  # float32 (D,)


def initial_checkpoint() -> LegacyCheckpoint:
    """Build a deterministic current-format checkpoint for migration tests."""

    dimensions = DIMENSIONS
    soc = jnp.zeros((dimensions.devices,), dtype=jnp.float32)
    indoor_temp = jnp.zeros((dimensions.devices,), dtype=jnp.float32)
    gen_p_prev = jnp.zeros((dimensions.devices,), dtype=jnp.float32)
    return LegacyCheckpoint(
        soc=soc.at[BATTERY_ROWS].set(
            jnp.linspace(0.35, 0.75, dimensions.batteries, dtype=jnp.float32)
        ),
        indoor_temp=indoor_temp.at[HEAT_PUMP_ROWS].set(
            jnp.linspace(
                18.0,
                22.0,
                dimensions.heat_pumps,
                dtype=jnp.float32,
            )
        ),
        gen_p_prev=gen_p_prev.at[GENERATOR_ROWS].set(
            jnp.linspace(
                -0.2,
                0.2,
                dimensions.generators,
                dtype=jnp.float32,
            )
        ),
    )


def initial_actions() -> ScalarActions:
    """Return deterministic float32 actions with all candidate shapes."""

    dimensions = DIMENSIONS
    return ScalarActions(
        battery=jnp.linspace(
            -0.8,
            0.8,
            dimensions.batteries,
            dtype=jnp.float32,
        ),
        heat_pump=jnp.linspace(
            0.0,
            1.0,
            dimensions.heat_pumps,
            dtype=jnp.float32,
        ),
        generator=jnp.linspace(
            -1.0,
            1.0,
            dimensions.generators,
            dtype=jnp.float32,
        ),
        degrading_battery=jnp.linspace(
            -0.6,
            0.6,
            dimensions.degrading_batteries,
            dtype=jnp.float32,
        ),
        thermal_store=jnp.linspace(
            -0.5,
            1.0,
            dimensions.thermal_stores,
            dtype=jnp.float32,
        ),
    )


def _initial_extensions() -> FrozenDict[str, Any]:
    """Return exact-size state for the two novel controllable devices."""

    dimensions = DIMENSIONS
    return freeze(
        {
            "degrading_battery": DegradingBatteryState(
                energy_fraction=jnp.full(
                    (dimensions.degrading_batteries,),
                    0.55,
                    dtype=jnp.float32,
                ),
                capacity_fraction=jnp.ones(
                    (dimensions.degrading_batteries,),
                    dtype=jnp.float32,
                ),
            ),
            "thermal_store": StratifiedThermalState(
                layer_temp_degC=jnp.broadcast_to(
                    jnp.asarray([45.0, 50.0, 55.0], dtype=jnp.float32),
                    (dimensions.thermal_stores, 3),
                ),
                compressor_on=jnp.zeros(
                    (dimensions.thermal_stores,),
                    dtype=jnp.bool_,
                ),
            ),
        }
    )


def build_candidate_state(
    candidate: str,
    checkpoint: LegacyCheckpoint | None = None,
) -> CandidateState:
    """Migrate current dense fields into one candidate state layout."""

    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate!r}; choose from {CANDIDATES}.")

    if checkpoint is None:
        checkpoint = initial_checkpoint()
    extensions = _initial_extensions()
    degrading = extensions["degrading_battery"]
    thermal = extensions["thermal_store"]

    if candidate == "typed_tuple":
        return (
            BatteryBatchState(soc=checkpoint.soc[BATTERY_ROWS]),
            HeatPumpBatchState(
                indoor_temp_degC=checkpoint.indoor_temp[HEAT_PUMP_ROWS]
            ),
            GeneratorBatchState(
                previous_power=checkpoint.gen_p_prev[GENERATOR_ROWS]
            ),
            DegradingBatteryState(
                energy_fraction=degrading.energy_fraction,
                capacity_fraction=degrading.capacity_fraction,
            ),
            StratifiedThermalState(
                layer_temp_degC=thermal.layer_temp_degC,
                compressor_on=thermal.compressor_on,
            ),
        )

    if candidate == "frozen_tree":
        return freeze(
            {
                "battery": BatteryBatchState(soc=checkpoint.soc[BATTERY_ROWS]),
                "heat_pump": HeatPumpBatchState(
                    indoor_temp_degC=checkpoint.indoor_temp[HEAT_PUMP_ROWS]
                ),
                "generator": GeneratorBatchState(
                    previous_power=checkpoint.gen_p_prev[GENERATOR_ROWS]
                ),
                "degrading_battery": degrading,
                "thermal_store": thermal,
            }
        )

    return ArraysPlusExtensionsState(
        soc=checkpoint.soc,
        indoor_temp=checkpoint.indoor_temp,
        gen_p_prev=checkpoint.gen_p_prev,
        extensions=extensions,
    )


def restore_legacy_checkpoint(
    candidate: str,
    state: CandidateState,
) -> LegacyCheckpoint:
    """Project one candidate back to the current three-field checkpoint."""

    if candidate == "arrays_plus_extensions":
        return LegacyCheckpoint(
            soc=state.soc,
            indoor_temp=state.indoor_temp,
            gen_p_prev=state.gen_p_prev,
        )

    checkpoint = initial_checkpoint()
    if candidate == "typed_tuple":
        battery, heat_pump, generator, _, _ = state
        soc = battery.soc
        indoor_temp = heat_pump.indoor_temp_degC
        gen_p_prev = generator.previous_power
    elif candidate == "frozen_tree":
        soc = state["battery"].soc
        indoor_temp = state["heat_pump"].indoor_temp_degC
        gen_p_prev = state["generator"].previous_power
    else:
        raise ValueError(f"Unknown candidate {candidate!r}; choose from {CANDIDATES}.")

    return LegacyCheckpoint(
        soc=jnp.zeros_like(checkpoint.soc).at[BATTERY_ROWS].set(soc),
        indoor_temp=jnp.zeros_like(checkpoint.indoor_temp)
        .at[HEAT_PUMP_ROWS]
        .set(indoor_temp),
        gen_p_prev=jnp.zeros_like(checkpoint.gen_p_prev)
        .at[GENERATOR_ROWS]
        .set(gen_p_prev),
    )


def _step_existing(
    soc: Array,
    indoor_temp: Array,
    gen_p_prev: Array,
    actions: ScalarActions,
) -> tuple[Array, Array, Array]:
    """Step the three existing scalar-state device batches."""

    next_soc = jnp.clip(soc + 0.02 * actions.battery, 0.0, 1.0)
    next_indoor_temp = (
        indoor_temp
        + 0.01 * (20.0 - indoor_temp)
        - 0.04 * actions.heat_pump
    )
    next_gen_p = jnp.clip(
        gen_p_prev + 0.1 * (actions.generator - gen_p_prev),
        -1.0,
        1.0,
    )
    return next_soc, next_indoor_temp, next_gen_p


def _step_degrading_battery(
    energy_fraction: Array,
    capacity_fraction: Array,
    action: Array,
) -> tuple[Array, Array]:
    """Step float32 ``(N_degrading_battery,)`` novel state leaves."""

    next_energy = jnp.clip(energy_fraction + 0.03 * action, 0.0, 1.0)
    next_capacity = jnp.clip(
        capacity_fraction - 1e-5 * jnp.abs(action),
        0.7,
        1.0,
    )
    return next_energy, next_capacity


def _step_thermal_store(
    layer_temp_degC: Array,
    action: Array,
) -> tuple[Array, Array]:
    """Step float32 ``(N_thermal_store, 3)`` and bool ``(N_thermal_store,)``."""

    mean_temp = jnp.mean(layer_temp_degC, axis=1, keepdims=True)
    mixing = 0.02 * (mean_temp - layer_temp_degC)
    heat_distribution = jnp.asarray([0.01, 0.03, 0.06], dtype=jnp.float32)
    next_layers = layer_temp_degC + mixing + action[:, None] * heat_distribution
    return next_layers, action > 0.0


def _observation(
    soc: Array,
    indoor_temp: Array,
    gen_p_prev: Array,
    degrading_energy: Array,
    degrading_capacity: Array,
    layer_temp_degC: Array,
    compressor_on: Array,
) -> Array:
    """Build one flat float32 ``(O,)`` probe of every physical state leaf."""

    return jnp.concatenate(
        (
            soc,
            indoor_temp,
            gen_p_prev,
            degrading_energy,
            degrading_capacity,
            layer_temp_degC.reshape(-1),
            compressor_on.astype(jnp.float32),
        )
    )


def transition_typed_tuple(
    state: TypedBatchState,
    actions: ScalarActions,
) -> tuple[TypedBatchState, Array]:
    """Step a positional tuple of typed, exact-size device-batch pytrees."""

    battery, heat_pump, generator, degrading, thermal = state
    soc, indoor_temp, gen_p_prev = _step_existing(
        battery.soc,
        heat_pump.indoor_temp_degC,
        generator.previous_power,
        actions,
    )
    energy, capacity = _step_degrading_battery(
        degrading.energy_fraction,
        degrading.capacity_fraction,
        actions.degrading_battery,
    )
    layers, compressor = _step_thermal_store(
        thermal.layer_temp_degC,
        actions.thermal_store,
    )
    next_state = (
        BatteryBatchState(soc=soc),
        HeatPumpBatchState(indoor_temp_degC=indoor_temp),
        GeneratorBatchState(previous_power=gen_p_prev),
        DegradingBatteryState(
            energy_fraction=energy,
            capacity_fraction=capacity,
        ),
        StratifiedThermalState(
            layer_temp_degC=layers,
            compressor_on=compressor,
        ),
    )
    return next_state, _observation(
        soc,
        indoor_temp,
        gen_p_prev,
        energy,
        capacity,
        layers,
        compressor,
    )


def transition_frozen_tree(
    state: FrozenDict[str, Any],
    actions: ScalarActions,
) -> tuple[FrozenDict[str, Any], Array]:
    """Step a statically named immutable state tree with exact-size leaves."""

    soc, indoor_temp, gen_p_prev = _step_existing(
        state["battery"].soc,
        state["heat_pump"].indoor_temp_degC,
        state["generator"].previous_power,
        actions,
    )
    energy, capacity = _step_degrading_battery(
        state["degrading_battery"].energy_fraction,
        state["degrading_battery"].capacity_fraction,
        actions.degrading_battery,
    )
    layers, compressor = _step_thermal_store(
        state["thermal_store"].layer_temp_degC,
        actions.thermal_store,
    )
    next_state = freeze(
        {
            "battery": BatteryBatchState(soc=soc),
            "heat_pump": HeatPumpBatchState(indoor_temp_degC=indoor_temp),
            "generator": GeneratorBatchState(previous_power=gen_p_prev),
            "degrading_battery": DegradingBatteryState(
                energy_fraction=energy,
                capacity_fraction=capacity,
            ),
            "thermal_store": StratifiedThermalState(
                layer_temp_degC=layers,
                compressor_on=compressor,
            ),
        }
    )
    return next_state, _observation(
        soc,
        indoor_temp,
        gen_p_prev,
        energy,
        capacity,
        layers,
        compressor,
    )


def transition_arrays_plus_extensions(
    state: ArraysPlusExtensionsState,
    actions: ScalarActions,
) -> tuple[ArraysPlusExtensionsState, Array]:
    """Step current dense arrays and two named exact-size extension batches."""

    soc, indoor_temp, gen_p_prev = _step_existing(
        state.soc[BATTERY_ROWS],
        state.indoor_temp[HEAT_PUMP_ROWS],
        state.gen_p_prev[GENERATOR_ROWS],
        actions,
    )
    degrading = state.extensions["degrading_battery"]
    energy, capacity = _step_degrading_battery(
        degrading.energy_fraction,
        degrading.capacity_fraction,
        actions.degrading_battery,
    )
    thermal = state.extensions["thermal_store"]
    layers, compressor = _step_thermal_store(
        thermal.layer_temp_degC,
        actions.thermal_store,
    )
    next_state = ArraysPlusExtensionsState(
        soc=state.soc.at[BATTERY_ROWS].set(soc),
        indoor_temp=state.indoor_temp.at[HEAT_PUMP_ROWS].set(indoor_temp),
        gen_p_prev=state.gen_p_prev.at[GENERATOR_ROWS].set(gen_p_prev),
        extensions=freeze(
            {
                "degrading_battery": DegradingBatteryState(
                    energy_fraction=energy,
                    capacity_fraction=capacity,
                ),
                "thermal_store": StratifiedThermalState(
                    layer_temp_degC=layers,
                    compressor_on=compressor,
                ),
            }
        ),
    )
    return next_state, _observation(
        soc,
        indoor_temp,
        gen_p_prev,
        energy,
        capacity,
        layers,
        compressor,
    )


TRANSITIONS: dict[str, Transition] = {
    "typed_tuple": transition_typed_tuple,
    "frozen_tree": transition_frozen_tree,
    "arrays_plus_extensions": transition_arrays_plus_extensions,
}


def canonical_observation(candidate: str, state: CandidateState) -> Array:
    """Read every state leaf in the same semantic order for comparison."""

    if candidate == "typed_tuple":
        battery, heat_pump, generator, degrading, thermal = state
        return _observation(
            battery.soc,
            heat_pump.indoor_temp_degC,
            generator.previous_power,
            degrading.energy_fraction,
            degrading.capacity_fraction,
            thermal.layer_temp_degC,
            thermal.compressor_on,
        )
    if candidate == "frozen_tree":
        return _observation(
            state["battery"].soc,
            state["heat_pump"].indoor_temp_degC,
            state["generator"].previous_power,
            state["degrading_battery"].energy_fraction,
            state["degrading_battery"].capacity_fraction,
            state["thermal_store"].layer_temp_degC,
            state["thermal_store"].compressor_on,
        )
    if candidate == "arrays_plus_extensions":
        extensions = state.extensions
        return _observation(
            state.soc[BATTERY_ROWS],
            state.indoor_temp[HEAT_PUMP_ROWS],
            state.gen_p_prev[GENERATOR_ROWS],
            extensions["degrading_battery"].energy_fraction,
            extensions["degrading_battery"].capacity_fraction,
            extensions["thermal_store"].layer_temp_degC,
            extensions["thermal_store"].compressor_on,
        )
    raise ValueError(f"Unknown candidate {candidate!r}; choose from {CANDIDATES}.")


def _batched_tree(tree: Any, batch_size: int) -> Any:
    """Broadcast every state/action leaf to ``(B, *leaf.shape)``."""

    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (batch_size, *leaf.shape)),
        tree,
    )


def build_batched_rollout(
    candidate: str,
    rollout_steps: int,
) -> Callable[[CandidateState, ScalarActions], tuple[CandidateState, Array]]:
    """Build a vmapped scan used for JAXPR, compile, and allocation evidence."""

    transition = TRANSITIONS[candidate]

    def rollout_one(
        initial_state: CandidateState,
        actions: ScalarActions,
    ) -> tuple[CandidateState, Array]:
        def step(
            state: CandidateState,
            _: None,
        ) -> tuple[CandidateState, Array]:
            next_state, observation = transition(state, actions)
            return next_state, jnp.sum(observation, dtype=jnp.float32)

        final_state, observation_sums = jax.lax.scan(
            step,
            initial_state,
            xs=None,
            length=rollout_steps,
        )
        return final_state, observation_sums[-1]

    return jax.vmap(rollout_one)


def _primitive_histogram(closed_jaxpr: Any) -> Counter[str]:
    """Count primitives recursively, including the body of ``scan``."""

    histogram: Counter[str] = Counter()

    def visit(value: Any) -> None:
        if hasattr(value, "eqns"):
            for equation in value.eqns:
                histogram[equation.primitive.name] += 1
                for parameter in equation.params.values():
                    visit(parameter)
            return
        if hasattr(value, "jaxpr"):
            visit(value.jaxpr)
            return
        if isinstance(value, (tuple, list)):
            for item in value:
                visit(item)

    visit(closed_jaxpr)
    return histogram


def _tree_metrics(tree: Any) -> dict[str, Any]:
    """Report physical payload and stable checkpoint paths for one state tree."""

    path_leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    leaves = [leaf for _, leaf in path_leaves]
    return {
        "leaf_count": len(leaves),
        "elements": sum(int(leaf.size) for leaf in leaves),
        "payload_bytes": sum(
            int(leaf.size * np.dtype(leaf.dtype).itemsize) for leaf in leaves
        ),
        "checkpoint_paths": [
            jax.tree_util.keystr(path) for path, _ in path_leaves
        ],
    }


def _legacy_round_trip(candidate: str, state: CandidateState) -> bool:
    """Check that migration preserves every pre-spike physical state value."""

    expected = initial_checkpoint()
    restored = restore_legacy_checkpoint(candidate, state)
    comparisons = jax.tree.map(jnp.array_equal, expected, restored)
    return all(bool(value) for value in jax.tree.leaves(comparisons))


def measure_candidate(
    candidate: str,
    *,
    batch_size: int,
    rollout_steps: int,
    timing_iterations: int,
) -> dict[str, Any]:
    """Compile and execute one state-layout candidate in the current process."""

    state = build_candidate_state(candidate)
    actions = initial_actions()
    batched_state = _batched_tree(state, batch_size)
    batched_actions = _batched_tree(actions, batch_size)
    rollout = build_batched_rollout(candidate, rollout_steps)

    closed_jaxpr = jax.make_jaxpr(rollout)(batched_state, batched_actions)
    primitives = _primitive_histogram(closed_jaxpr)

    lowered = jax.jit(rollout).lower(batched_state, batched_actions)
    compile_start = time.perf_counter()
    executable = lowered.compile()
    compile_seconds = time.perf_counter() - compile_start

    jax.block_until_ready(executable(batched_state, batched_actions))
    timing_start = time.perf_counter()
    for _ in range(timing_iterations):
        result = executable(batched_state, batched_actions)
    jax.block_until_ready(result)
    execution_seconds = (
        time.perf_counter() - timing_start
    ) / timing_iterations

    memory = executable.memory_analysis()
    state_metrics = _tree_metrics(state)
    state_metrics["batched_payload_bytes"] = (
        state_metrics["payload_bytes"] * batch_size
    )
    return {
        "candidate": candidate,
        "state": state_metrics,
        "legacy_checkpoint_round_trip": _legacy_round_trip(candidate, state),
        "jaxpr": {
            "equations_recursive": sum(primitives.values()),
            "gather": primitives["gather"],
            "scatter": primitives["scatter"],
            "scatter_add": primitives["scatter-add"],
            "primitive_histogram": dict(sorted(primitives.items())),
        },
        "compile_seconds": compile_seconds,
        "execution_seconds_per_rollout": execution_seconds,
        "compiled_memory": {
            "argument_bytes": int(memory.argument_size_in_bytes),
            "output_bytes": int(memory.output_size_in_bytes),
            "temporary_bytes": int(memory.temp_size_in_bytes),
            "alias_bytes": int(memory.alias_size_in_bytes),
            "generated_code_bytes": int(memory.generated_code_size_in_bytes),
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=CANDIDATES)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--timing-iterations", type=int, default=50)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if min(args.batch_size, args.rollout_steps, args.timing_iterations) <= 0:
        raise ValueError("Benchmark sizes and timing iterations must be positive.")

    result = {
        "schema_version": "sageflex-state-layout-spike-0.1",
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
        },
        "dimensions": asdict(DIMENSIONS),
        "batch_size": args.batch_size,
        "rollout_steps": args.rollout_steps,
        "timing_iterations": args.timing_iterations,
        "result": measure_candidate(
            args.candidate,
            batch_size=args.batch_size,
            rollout_steps=args.rollout_steps,
            timing_iterations=args.timing_iterations,
        ),
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
