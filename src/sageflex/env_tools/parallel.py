"""Environment-axis device placement without changing learner equations."""

from collections.abc import Callable
from copy import copy
from functools import partial
from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.extend.core import ClosedJaxpr, jaxpr_as_fun
from jax.ref import Ref, new_ref
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np

if TYPE_CHECKING:
    from sageflex.envs.grid_env import GridEnv


def initialize_environment_collective(device_ids):
    """Initialize the selected device clique before allocating a large model."""
    devices = np.asarray([jax.local_devices()[index] for index in device_ids])
    mesh = Mesh(devices, ("environments",), axis_types=(AxisType.Auto,))
    partition = PartitionSpec("environments")
    ranks = jax.device_put(np.ones(mesh.size, dtype=np.float32), NamedSharding(mesh, partition))
    total = jax.jit(jax.shard_map(
        lambda local: jax.lax.psum(local, "environments"), mesh=mesh,
        in_specs=partition, out_specs=PartitionSpec(), check_vma=False,
    ))
    jax.block_until_ready(total(ranks))


def environment_batch_functions(
    env: "GridEnv", training_device_ids: tuple[int, ...] | None,
) -> tuple[Callable[..., Any], Callable[..., Any], dict[str, Any]]:
    """Return batched reset/step functions and learner input shardings.

    With no device selection, use the existing ``vmap`` calls. Otherwise split
    leading environment rows evenly across the selected local devices. Each
    network replica binds its own foreign-solver resources at construction.
    The learner keeps global arrays; JAX reduces gradients before its existing
    gradient clipping and optimizer update.
    """
    if training_device_ids is None:
        return jax.vmap(env.reset_env), jax.vmap(env.step_arrays), {}

    devices = [jax.local_devices()[index] for index in training_device_ids]
    mesh = Mesh(np.asarray(devices), ("environments",), axis_types=(AxisType.Auto,))
    replicas = []
    for device in devices:
        replica = copy(env)
        replica.network = env.network.to_device(device)
        replicas.append(replica)

    def map_environments(functions):
        branches = tuple(jax.vmap(function) for function in functions)
        return _shard_local_solver_caches(branches, mesh)

    replicated = NamedSharding(mesh, PartitionSpec())
    return (
        map_environments(tuple(replica.reset_env for replica in replicas)),
        map_environments(tuple(replica.step_arrays for replica in replicas)),
        dict(
            in_shardings=(replicated, NamedSharding(mesh, PartitionSpec("environments"))),
            out_shardings=replicated,
        ),
    )


def _shard_local_solver_caches(functions, mesh):
    """Keep numerical Refs local; only array residuals leave each device.

    JAX 0.11 cannot unshard a Ref saved by a custom VJP. Lift closed Refs
    into explicit local inputs, then remove them from the saved pullback
    PyTree. The backward restores those same local Refs without replaying PF.
    """
    device_count = mesh.size
    partition = PartitionSpec('environments')
    ref_cache = {}

    def mapped(*arrays):
        local_shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(
            (x.shape[0] // device_count, *x.shape[1:]), x.dtype), arrays)
        local_branches = []
        global_refs = []
        for function in functions:
            traced, output_shapes = jax.make_jaxpr(function, return_shape=True)(*local_shapes)
            # This is build-time numerical resource binding, not input checking.
            flags = tuple(isinstance(c, Ref) for c in traced.consts)
            refs = tuple(c for c, flag in zip(traced.consts, flags) if flag)
            ref_vars = tuple(v for v, flag in zip(traced.jaxpr.constvars, flags) if flag)
            other_vars = tuple(v for v, flag in zip(traced.jaxpr.constvars, flags) if not flag)
            constants = tuple(c for c, flag in zip(traced.consts, flags) if not flag)
            graph = traced.jaxpr.replace(constvars=other_vars,
                invars=(*ref_vars, *traced.jaxpr.invars))
            evaluate = jaxpr_as_fun(ClosedJaxpr(graph, constants))
            output_tree = jax.tree.structure(output_shapes)
            resource_indices = tuple(range(len(global_refs), len(global_refs)+len(refs)))
            for ref in refs:
                if id(ref) not in ref_cache:
                    with jax.ensure_compile_time_eval():
                        # Each shard starts empty and creates its own factors.
                        # A factor ID from another device is never copied here.
                        initial = jax.device_put(jnp.zeros((ref.shape[0]*device_count, *ref.shape[1:]), ref.dtype),
                            NamedSharding(mesh, partition))
                        ref_cache[id(ref)] = new_ref(initial, kind='no_grad_no_remat')
                global_refs.append(ref_cache[id(ref)])

            def local(arguments, resources, evaluate=evaluate, output_tree=output_tree, resource_indices=resource_indices):
                return jax.tree.unflatten(output_tree,
                    evaluate(*(resources[i] for i in resource_indices), *jax.tree.leaves(arguments)))

            local_branches.append(local)
        if not global_refs:
            return jax.shard_map(
                lambda *args: jax.lax.switch(jax.lax.axis_index("environments"), functions, *args),
                mesh=mesh, in_specs=partition, out_specs=partition, check_vma=False,
            )(*arrays)
        global_refs = tuple(global_refs)

        def choose(branches, *arguments):
            @jax.custom_batching.custom_vmap
            def select(*operands):
                return jax.lax.switch(
                    jax.lax.axis_index("environments"), branches, *operands,
                )

            @select.def_vmap
            def select_batched(axis_size, in_batched, *operands):
                # Batch each local branch first. JAX cannot vmap a switch
                # whose branches have Ref effects, even for a fixed index.
                axes = jax.tree.map(lambda batched: 0 if batched else None, in_batched)
                batched_branches = tuple(jax.vmap(branch, in_axes=axes) for branch in branches)
                outputs = choose(batched_branches, *operands)
                return outputs, jax.tree.map(lambda _: True, outputs)

            return select(*arguments)
        forward = jax.shard_map(lambda *arguments: choose(local_branches, *arguments), mesh=mesh, in_specs=(partition, partition),
            out_specs=partition, check_vma=False)

        @jax.custom_vjp
        def call(arguments, resources):
            return forward(arguments, resources)

        def forward_with_pullback(arguments, resources):
            apply_functions: dict[int, Callable[..., Any]] = {}

            def linearize(arguments, resources, index):
                local = local_branches[index]
                outputs, pullback = jax.vjp(lambda args: local(args, resources), arguments)
                leaves, structure = jax.tree.flatten(pullback)
                positions = tuple(next((i for i, ref in enumerate(resources) if ref is leaf), None)
                    if isinstance(leaf, Ref) else None for leaf in leaves)
                residual_arrays = tuple(leaf for leaf, position in zip(leaves, positions) if position is None)
                shapes = tuple(leaf.shape for leaf in residual_arrays)

                def apply(*packed):
                    *saved_arrays, cotangent, resources = packed
                    remaining = iter(x.reshape(shape) for x, shape in zip(saved_arrays, shapes))
                    restored = tuple(next(remaining) if position is None else resources[position]
                        for position in positions)
                    return jax.tree.unflatten(structure, restored)(cotangent)[0]

                apply_functions[index] = apply
                return outputs, tuple(x.reshape(-1) for x in residual_arrays)

            forward_branches = tuple(partial(linearize, index=i) for i in range(len(local_branches)))
            outputs, saved_arrays = jax.shard_map(lambda *args: choose(forward_branches, *args), mesh=mesh,
                in_specs=(partition, partition), out_specs=(partition, partition),
                check_vma=False)(arguments, resources)
            # Trace each device branch before switch: Ref residuals cannot
            # participate in JAX's conditional-output join either.
            frozen_functions = tuple(apply_functions[i] for i in range(len(local_branches)))

            def apply(*packed):
                return choose(frozen_functions, *packed)
            pullback = jax.tree_util.Partial(apply, *saved_arrays)
            return outputs, (pullback, resources)

        def backward(saved, cotangent):
            pullback, resources = saved
            gradients = jax.shard_map(lambda pb, g, refs: pb(g, refs), mesh=mesh,
                in_specs=(partition, partition, partition), out_specs=partition,
                check_vma=False)(pullback, cotangent, resources)
            return gradients, None

        call.defvjp(forward_with_pullback, backward)
        return call(arrays, global_refs)

    return mapped
