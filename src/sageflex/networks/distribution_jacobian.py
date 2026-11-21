"""Complete sparse KCL adjoints for three-phase and compact distribution PF."""

from functools import cache, partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from sageflex.networks.bordered_adjoint import prepare_bordered_adjoint
from sageflex.networks.linear_solvers import load_sparsax, make_cudss_refactor_solve
from sageflex.networks.native_lu import SparseLU


def make_distribution_adjoint(
    admittance, current_function, *, phases_per_block, linear_solver,
    device_id=0, return_fixed_point_adjoint=False,
):
    """Bind the complete sparse real KCL Jacobian-transpose solve.

    Construction uses a SciPy admittance matrix. The returned implicit-VJP
    callback takes a float64 root ``[Re V, Im V]``. ABC parameters are complex
    ``(wye, delta)`` arrays in VA. Compact feeders take one kVA array.
    Callers using fixed-point coordinates receive ``cotangent + (dI/dV).T @ mu``.
    This equals ``Y_real.T @ mu`` and avoids cancellation.
    ``solver_context`` contains forward convergence and the numerical factor_cache.
    No Jacobian is assembled or factored until the callback runs in reverse
    mode. Each direct backend solves the complete 2N-dimensional system.
    """
    build = partial(_bind_distribution_adjoint, admittance, current_function, phases_per_block,
                    linear_solver, device_id, return_fixed_point_adjoint)
    if linear_solver != "native_lu":
        return build()

    # Cache only host coefficients and symbolic indices. Forward-only models
    # never allocate the doubled real KCL pattern. Each reverse trace can use
    # the same plan with its own operating-point voltages and powers.
    native_plan = cache(build)

    def native_transpose(*operands):
        solve, _ = native_plan()
        return solve(*operands)

    return native_transpose, None


def _bind_distribution_adjoint(admittance, current_function, phases_per_block,
                               linear_solver, device_id, return_fixed_point_adjoint):
    size = admittance.shape[0]
    num_blocks = size // phases_per_block
    block_width = 2 * phases_per_block
    real_admittance = cast(sparse.csr_matrix, sparse.bmat(
        [[admittance.real, -admittance.imag],
         [admittance.imag, admittance.real]], format="csr",
    ))
    transpose_admittance = real_admittance.transpose().tocsr()
    local_indices = np.concatenate((np.arange(size).reshape(num_blocks, phases_per_block),
        size + np.arange(size).reshape(num_blocks, phases_per_block)), axis=1)
    block_shape = (num_blocks, block_width, block_width)
    block_rows = np.broadcast_to(local_indices[:, :, None], block_shape).ravel()
    block_columns = np.broadcast_to(local_indices[:, None, :], block_shape).ravel()
    pattern = (abs(transpose_admittance) + sparse.coo_matrix(
        (np.ones(block_rows.size), (block_rows, block_columns)), shape=real_admittance.shape)).tocsr()
    pattern.sort_indices()
    def local_current(voltage_real, wye, delta):
        voltage = voltage_real[:phases_per_block] + 1j * voltage_real[phases_per_block:]
        current = (current_function(voltage, wye) if phases_per_block == 1
                   else current_function(voltage, wye, delta))
        return jnp.concatenate((current.real, current.imag))

    current_jacobians = jax.vmap(jax.jacfwd(local_current, argnums=0))

    def operating_blocks(root, powers, forward_is_converged):
        # A failed row still needs a finite unused block under vmap. Its
        # gradient remains invalid at the common implicit-VJP boundary.
        safe_root = jnp.where(forward_is_converged, root, jnp.ones_like(root))
        if phases_per_block == 1:
            wye = jnp.where(forward_is_converged, powers, 0.)
            delta = jnp.zeros_like(wye)
        else:
            wye = jnp.where(forward_is_converged, powers[0], 0.)
            delta = jnp.where(forward_is_converged, powers[1], 0.)
        local_voltage = jnp.concatenate((safe_root[:size].reshape(num_blocks, phases_per_block),
                                         safe_root[size:].reshape(num_blocks, phases_per_block)), axis=1)
        return current_jacobians(local_voltage,
            wye.reshape(num_blocks, phases_per_block), delta.reshape(num_blocks, phases_per_block))

    if linear_solver == "native_lu" and not return_fixed_point_adjoint:
        bordered = prepare_bordered_adjoint(admittance, transpose_admittance, pattern, phases_per_block)
        if bordered is not None:
            def solve_bordered(apply_transpose, cotangent, root, powers, model_context, solver_context):
                return bordered(operating_blocks(root, powers, solver_context[0]), cotangent)
            return solve_bordered, None

    rows_host = np.repeat(np.arange(2 * size), np.diff(pattern.indptr))
    columns_host = pattern.indices
    fixed_coefficients = np.asarray(transpose_admittance[rows_host, columns_host]).ravel()
    row_block = (rows_host % size) // phases_per_block
    column_block = (columns_host % size) // phases_per_block
    same_block = row_block == column_block
    block_indices = row_block.astype(np.int32)
    row_component = (rows_host % phases_per_block + (rows_host >= size) * phases_per_block).astype(np.int32)
    column_component = (columns_host % phases_per_block + (columns_host >= size) * phases_per_block).astype(np.int32)

    if linear_solver != "native_lu":
        fixed_coefficients, same_block, block_indices, row_component, column_component = jax.device_put(
            (fixed_coefficients, same_block, block_indices, row_component, column_component))

    factor_cache = None
    if linear_solver == 'sparsax_klu':
        backend = load_sparsax()
        rows = jnp.asarray(rows_host, jnp.int32)
        columns = jnp.asarray(columns_host, jnp.int32)
    elif linear_solver == 'native_lu':
        conductors = np.tile(np.arange(size, dtype=np.int32), 2)
        refactor_adjoint = SparseLU.from_pattern(rows_host, columns_host, conductors).prepare_repeated_rhs()
    else:
        offsets = jnp.asarray(pattern.indptr, jnp.int32)
        columns = jnp.asarray(columns_host, jnp.int32)
        direct_solve, factor_cache = make_cudss_refactor_solve(offsets, columns, 2 * size, device_id)

    def solve_transpose(apply_transpose, cotangent, root, powers, model_context, solver_context):
        forward_is_converged, factor_cache = solver_context
        current_blocks = operating_blocks(root, powers, forward_is_converged)
        current_transpose = current_blocks[block_indices, column_component, row_component]
        coefficients = fixed_coefficients - jnp.where(same_block, current_transpose, 0.)
        if linear_solver == 'sparsax_klu':
            def solve_rhs(rhs):
                return backend.lu_solve(rows, columns, coefficients, rhs)
        elif linear_solver == 'native_lu':
            solve_rhs = refactor_adjoint(coefficients)
        else:
            def solve_rhs(rhs):
                with jax.disable_jit(False):
                    return direct_solve(coefficients, rhs, factor_cache)

        def represented_adjoint(kcl_adjoint, right_hand_side):
            if not return_fixed_point_adjoint:
                return kcl_adjoint
            grouped_adjoint = jnp.stack((kcl_adjoint[:size], kcl_adjoint[size:]), axis=1)
            current_pullback = jnp.einsum('bij,bi->bj', current_blocks, grouped_adjoint)
            represented = right_hand_side + jnp.concatenate((current_pullback[:, 0], current_pullback[:, 1]))
            return represented

        kcl_adjoint = solve_rhs(cotangent)
        adjoint = represented_adjoint(kcl_adjoint, cotangent)
        if linear_solver in ('sparsax_klu', 'native_lu'):
            can_refine = (forward_is_converged & jnp.all(jnp.isfinite(kcl_adjoint))
                          & jnp.all(jnp.isfinite(adjoint)))
            # One direct linear refinement, not a load-current split iteration.
            residual = jnp.where(can_refine, cotangent - apply_transpose(adjoint), 0.)
            correction = solve_rhs(residual)
            correction = represented_adjoint(correction, residual)
            adjoint = jnp.where(can_refine, adjoint + correction, adjoint)
        return adjoint

    return solve_transpose, factor_cache
