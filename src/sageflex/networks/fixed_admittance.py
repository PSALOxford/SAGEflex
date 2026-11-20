"""Reusable direct solves for the complex non-slack feeder admittance.

Independent conductor domains have diagonal block D and couplings B and C
to the separator. Elimination gives S = Y_ss - C D^-1 B. The stored maps
reduce a right-hand side to [b_s - C D^-1 b_i, D^-1 b_i] and recover the
interior voltage as D^-1 b_i - D^-1 B v_s. Apply the transposed maps in
reverse order for the ordinary complex transpose used by JAX.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.experimental.sparse import BCSR
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from sageflex.networks.native_lu import SparseLU, apply_row_pivots


def _separate_conductors(graph, domain_size):
    """Cut breadth-first levels until independent domains fit a small dense block."""
    domains = []
    separators = []

    def visit(nodes):
        if len(nodes) <= domain_size:
            domains.append(nodes)
            return
        subgraph = graph[nodes][:, nodes]
        count, labels = csgraph.connected_components(subgraph, directed=False)
        if count > 1:
            order = np.argsort(labels, kind="stable")
            for component in np.split(nodes[order], np.cumsum(np.bincount(labels))[:-1]):
                visit(component)
            return
        first = csgraph.dijkstra(subgraph, directed=False, indices=0, unweighted=True)
        depth = csgraph.dijkstra(subgraph, directed=False, indices=first.argmax(), unweighted=True).astype(np.int32)
        width = np.bincount(depth)
        if len(width) <= 2:
            domains.append(nodes[:domain_size])
            separators.append(nodes[domain_size:])
            return
        # A BFS level separates all lower levels from all higher levels.
        left = np.cumsum(width) - width
        right = len(nodes) - left - width
        score = width[1:-1] / np.sqrt(left[1:-1] * right[1:-1])
        cut = 1 + score.argmin()
        separators.append(nodes[depth == cut])
        visit(nodes[depth < cut])
        visit(nodes[depth > cut])

    visit(np.arange(graph.shape[0], dtype=np.int32))
    separator = np.sort(np.concatenate(separators)) if separators else np.empty(0, dtype=np.int32)
    return domains, separator


def _symmetric_graph(matrix):
    graph = matrix.copy()
    graph.data = np.ones(matrix.nnz, dtype=bool)
    return graph.maximum(graph.T).tocsr()


def _coordinates(matrix):
    rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
    return rows * matrix.shape[1] + matrix.indices


def _entry_slots(keys, rows, columns, dimension):
    coordinates = rows.astype(np.int64) * dimension + columns
    entries = np.searchsorted(keys, coordinates)
    valid = (rows < dimension) & (columns < dimension)
    present = keys[np.minimum(entries, len(keys) - 1)] == coordinates
    return np.where(valid & present, entries, len(keys)).astype(np.int32)


def _partition(graph, domain_size):
    domains, separator = _separate_conductors(graph, domain_size)
    boundaries = [np.intersect1d(np.unique(graph[nodes].indices), separator) for nodes in domains]
    return domains, separator, boundaries


class _SubstitutionMap(NamedTuple):
    csr: BCSR
    row_groups: tuple
    restore_order: jax.Array

    def __matmul__(self, rhs):
        # Row reductions avoid CPU scatter. Accelerators use JAX's CSR product.
        def row_product(x):
            rows = [jnp.sum(weights * x[columns], axis=1) for columns, weights in self.row_groups]
            return jnp.concatenate(rows)[self.restore_order]

        return jax.lax.platform_dependent(rhs, cpu=row_product, default=lambda x: self.csr @ x)


def _sparse_operator(rows, columns, n):
    order = np.lexsort((columns, rows)).astype(np.int32)
    lengths = np.bincount(rows, minlength=n)
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    sorted_columns = columns[order].astype(np.int32)
    widths = np.asarray([1 << (max(1, int(length)) - 1).bit_length() for length in lengths])
    groups = []
    equations = []
    for width in np.unique(widths):
        members = np.flatnonzero(widths == width)
        offset = np.arange(width)
        valid = offset < lengths[members, None]
        entries = np.where(valid, offsets[members, None] + offset, 0)
        slots = np.where(valid, order[entries], len(order)).astype(np.int32)
        groups.append((sorted_columns[entries], slots))
        equations.append(members)
    restore = np.argsort(np.concatenate(equations)).astype(np.int32)

    def bind(coefficients):
        csr = BCSR((coefficients[order], jnp.asarray(sorted_columns), jnp.asarray(offsets)),
                   shape=(n, n), indices_sorted=True, unique_indices=True)
        padded = jnp.pad(coefficients, (0, 1))
        row_groups = tuple((jnp.asarray(indices), padded[slots]) for indices, slots in groups)
        return _SubstitutionMap(csr, row_groups, jnp.asarray(restore))
    return bind


def _paired_operators(rows, columns, n):
    rows = np.concatenate(rows)
    columns = np.concatenate(columns)
    return _sparse_operator(rows, columns, n), _sparse_operator(columns, rows, n)


def _factor_domains(diagonal, right, left):
    """Build local inverse and transfer maps from a pivoted LU per domain."""
    factors = jsl.lu_factor(diagonal)
    identity = jnp.broadcast_to(jnp.eye(diagonal.shape[-1], dtype=diagonal.dtype), diagonal.shape)
    inverse = jsl.lu_solve(factors, identity)
    right_weights = jsl.lu_solve(factors, right)
    left_weights = jsl.lu_solve(factors, left.swapaxes(-2, -1), trans=1).swapaxes(-2, -1)
    absolute_matrix, absolute_inverse = jnp.abs(diagonal), jnp.abs(inverse)
    amplification = jnp.maximum(jnp.max(absolute_matrix @ absolute_inverse, axis=(-2, -1)),
                                jnp.max(absolute_inverse @ absolute_matrix, axis=(-2, -1)))
    amplification = jnp.maximum(amplification, jnp.max(jnp.abs(right_weights), axis=(-2, -1)))
    amplification = jnp.maximum(amplification, jnp.max(jnp.abs(left_weights), axis=(-2, -1)))
    stable = amplification < 1. / np.sqrt(np.finfo(np.float64).eps)
    return inverse, right_weights, left_weights, left @ right_weights, stable


class _DomainIndices(NamedTuple):
    diagonal: np.ndarray
    right: np.ndarray
    left: np.ndarray
    interiors: tuple
    edges: tuple
    border: tuple


def _stage(pattern, values, domains, separator, boundaries):
    """Assemble both substitution maps and the sparse Schur complement."""
    n = pattern.shape[0]
    retained = len(separator)
    keys = _coordinates(pattern)
    order = np.concatenate((separator, *domains))
    position = np.zeros(n, dtype=np.int32)
    position[order] = np.arange(n, dtype=np.int32)
    rhs_rows, rhs_columns = [np.arange(retained)], [separator]
    voltage_rows, voltage_columns = [order], [np.arange(n)]
    subpattern = pattern[separator][:, separator].tocsr()
    original = _coordinates(subpattern)
    updates = [original]
    subslots = (_entry_slots(keys, separator[original // retained], separator[original % retained], n)
                if retained else np.empty(0, np.int32))

    groups = {}
    buckets = []
    for index, nodes in enumerate(domains):
        width = 1 << (len(nodes) - 1).bit_length()
        groups.setdefault(width, []).append(index)
    for width, group in groups.items():
        border = max(1, max(len(boundaries[i]) for i in group))
        interior = np.full((len(group), width), n, dtype=np.int32)
        interface = np.full((len(group), border), n, dtype=np.int32)
        for slot, i in enumerate(group):
            interior[slot, :len(domains[i])] = domains[i]
            interface[slot, :len(boundaries[i])] = boundaries[i]

        d_slots = _entry_slots(keys, interior[:, :, None], interior[:, None, :], n)
        padding = (interior == n)[:, :, None] & np.eye(width, dtype=bool)
        d_slots[padding] = len(keys) + 1
        b_slots = _entry_slots(keys, interior[:, :, None], interface[:, None, :], n)
        c_slots = _entry_slots(keys, interface[:, :, None], interior[:, None, :], n)
        inside = np.nonzero((interior < n)[:, :, None] & (interior < n)[:, None, :])
        block, row, col = inside
        rhs_rows.append(position[interior[block, row]])
        rhs_columns.append(interior[block, col])
        edges = np.nonzero((interface < n)[:, :, None] & (interior < n)[:, None, :])
        block, row, col = edges
        rhs_rows.append(position[interface[block, row]])
        rhs_columns.append(interior[block, col])
        voltage_rows.append(interior[block, col])
        voltage_columns.append(position[interface[block, row]])
        shared = np.nonzero((interface < n)[:, :, None] & (interface < n)[:, None, :])
        block, row, col = shared
        updates.append(position[interface[block, row]].astype(np.int64) * retained + position[interface[block, col]])
        buckets.append(_DomainIndices(d_slots, b_slots, c_slots, inside, edges, shared))

    entries, destinations = np.unique(np.concatenate(updates), return_inverse=True)
    reduced = (sparse.csr_matrix((np.ones(len(entries), dtype=bool), (entries // retained, entries % retained)),
                                 shape=(retained, retained)) if retained else sparse.csr_matrix((0, 0), dtype=bool))
    down, down_t = _paired_operators(rhs_rows, rhs_columns, n)
    up, up_t = _paired_operators(voltage_rows, voltage_columns, n)
    restore = np.argsort(np.concatenate(list(groups.values())))

    @jax.jit
    def assemble(coefficients):
        padded = jnp.concatenate((coefficients, jnp.array([0, 1], coefficients.dtype)))
        lower = [jnp.ones(retained, coefficients.dtype)]
        upper = [jnp.ones(n, coefficients.dtype)]
        schur = [coefficients[subslots]]
        safe = []
        for block in buckets:
            inv, right, left, update, stable = _factor_domains(
                padded[block.diagonal], padded[block.right], padded[block.left])
            h, row, col = block.edges
            lower.extend((inv[block.interiors], -left[h, row, col]))
            upper.append(-right[h, col, row])
            schur.append(-update[block.border])
            safe.append(stable)
        rhs_map, voltage_map = jnp.concatenate(lower), jnp.concatenate(upper)
        next_values = jnp.zeros(len(entries), coefficients.dtype).at[destinations].add(jnp.concatenate(schur))
        return ((down(rhs_map), up(voltage_map), up_t(voltage_map), down_t(rhs_map)),
                next_values, jnp.concatenate(safe)[restore])

    operators, next_values, stable = assemble(values)
    return (retained, *operators), reduced, next_values, np.asarray(stable)


def factor_admittance(matrix, *, domain_size=32, core_size=96):
    """Factor the fixed Y once, then apply sparse block substitutions to each RHS."""
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    operator = BCSR.from_scipy_sparse(matrix)
    pattern, values = matrix, jnp.asarray(matrix.data)
    stages = []
    wide_core = None
    while pattern.shape[0] > core_size:
        graph = _symmetric_graph(pattern)
        domains, separator, boundaries = _partition(graph, domain_size)
        stage, reduced, next_values, stable = _stage(pattern, values, domains, separator, boundaries)
        if not np.all(stable):
            # Delay unsafe interior pivots to the separator, where more equations are available.
            separator = np.sort(np.concatenate([separator, *(d for d, keep in zip(domains, stable) if not keep)]))
            domains = [d for d, keep in zip(domains, stable) if keep]
            boundaries = [b for b, keep in zip(boundaries, stable) if keep]
            if not domains:
                if pattern.shape[0] > 2 * core_size:
                    wide_core = _wide_pivot_core(pattern, values)
                break
            stage, reduced, next_values, _ = _stage(pattern, values, domains, separator, boundaries)
        stages.append(stage)
        pattern, values = reduced, next_values
    n = pattern.shape[0]
    if n and wide_core is None:
        keys = _coordinates(pattern)
        core = jnp.zeros((n, n), values.dtype).at[keys // n, keys % n].set(values)
        factors = jsl.lu_factor(core)

    def substitute(rhs, transpose):
        local = []
        for size, down, _, up_t, _ in stages:
            reduced = (up_t if transpose else down) @ rhs
            local.append(reduced[size:])
            rhs = reduced[:size]
        if wide_core is not None:
            x = wide_core[int(transpose)](rhs)
        else:
            x = jsl.lu_solve(factors, rhs, trans=int(transpose)) if n else rhs
        for (_, _, up, _, down_t), y in zip(reversed(stages), reversed(local), strict=True):
            x = (down_t if transpose else up) @ jnp.concatenate((x, y))
        return x

    if stages:
        wide = _wide_pivot_core(matrix, jnp.asarray(matrix.data))
        certify = (_backward_error(matrix), _backward_error(matrix.T.tocsr()))

    def checked(rhs, transpose):
        x = substitute(rhs, transpose)
        if not stages:
            return x
        direction = int(transpose)
        valid = certify[direction](rhs, x)
        return apply_row_pivots(wide[direction], (rhs,), x, ~valid)

    def solve(rhs):
        return jax.lax.custom_linear_solve(lambda x: operator @ x, rhs,
            solve=lambda _, b: checked(b, False), transpose_solve=lambda _, g: checked(g, True))
    return solve


def _backward_error(matrix):
    """Check every complex equation of the original matrix or its transpose."""
    lengths = np.diff(matrix.indptr)
    # A feeder usually fits in one small accelerator tile. CPU reductions
    # can avoid the extra padded multiplies by grouping equal-length rows.
    def group_checks(widths):
        groups = []
        for width in np.unique(widths):
            rows = np.flatnonzero(widths == width).astype(np.int32)
            offset = np.arange(min(width, lengths[rows].max()))
            valid = offset < lengths[rows, None]
            slots = np.where(valid, matrix.indptr[rows, None] + offset, 0)
            coefficients = np.where(valid, matrix.data[slots], 0.)
            groups.append((rows, matrix.indices[slots], jnp.asarray(coefficients), jnp.asarray(np.abs(coefficients))))

        def check(rhs, voltage):
            magnitude = jnp.abs(voltage)
            tests = []
            for rows, columns, coefficients, absolute in groups:
                residual = jnp.abs(rhs[rows] - jnp.sum(coefficients * voltage[columns], axis=1))
                scale = jnp.abs(rhs[rows]) + jnp.sum(absolute * magnitude[columns], axis=1)
                tests.append(jnp.all(jnp.isfinite(scale) & (residual <= 1e-11 * scale)))
            return jnp.all(jnp.stack(tests))
        return check

    widths = np.asarray([max(16, 1 << (max(1, int(n)) - 1).bit_length()) for n in lengths])
    exact_rows = group_checks(lengths)
    tiled_rows = group_checks(widths)

    def certify(rhs, voltage):
        return jax.lax.platform_dependent(rhs, voltage, cpu=exact_rows, default=tiled_rows)
    return certify


def _wide_pivot_core(pattern, values):
    n = pattern.shape[0]
    keys = _coordinates(pattern)
    row, col = keys // n, keys % n
    coordinates = np.tile(np.arange(n, dtype=np.int32), 2)
    layouts = []
    def bind(i, j):
        rows = np.concatenate((i, i, n + i, n + i))
        columns = np.concatenate((j, n + j, j, n + j))
        order = np.lexsort((columns, rows))
        rr, cc = rows[order], columns[order]
        if layouts and np.array_equal(layouts[0].rows, rr) and np.array_equal(layouts[0].columns, cc):
            plan = layouts[0]
        else:
            plan = SparseLU.from_pattern(rr, cc, coordinates)
            layouts.append(plan)
        entries = jnp.concatenate((values.real, -values.imag, values.imag, values.real))[order]
        def solve(rhs):
            x = plan.solve_pivoted(entries, jnp.concatenate((rhs.real, rhs.imag)))
            return x[:n] + 1j * x[n:]
        return solve
    return bind(row, col), bind(col, row)
