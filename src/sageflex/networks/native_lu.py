"""Sparse direct elimination for the polar transmission Newton equations.

Independent low-degree buses form a Schur complement. If the local bus
blocks give an inaccurate linear solution, the same system is refactorized
with pivot rows selected from all active equations. Both layouts use only
bus connectivity. All numerical operations use standard JAX.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from sageflex.networks.bus_schur import BusSchur


@dataclass
class _Front:
    variables: np.ndarray
    rows: list[int]
    children: list[int]
    boundary: np.ndarray
    row_count: int
    level: int


@dataclass(frozen=True)
class _Panel:
    entries: np.ndarray
    variables: np.ndarray
    boundary: np.ndarray
    offset: int


@dataclass(frozen=True)
class _PivotTree:
    entries: np.ndarray
    starts: np.ndarray
    offsets: np.ndarray
    heights: np.ndarray
    pivots: np.ndarray
    trailing: np.ndarray
    variables: np.ndarray
    boundary: np.ndarray
    height: int

    @classmethod
    def pack(cls, panels, dimension):
        # One loop body handles the rare wider-pivot factorization. Keeping the
        # CSR assembly indices packed avoids one compiled LU for every front.
        pivot_limit = max(panel.variables.shape[1] for panel in panels)
        boundary_limit = max(panel.boundary.shape[1] for panel in panels)
        count = sum(len(panel.variables) for panel in panels)
        variables = np.full((count, pivot_limit), dimension, np.int32)
        boundary = np.full((count, boundary_limit), dimension, np.int32)
        starts, offsets, heights, pivots, trailing = [], [], [], [], []
        start = index = 0
        max_height = 0
        for panel in panels:
            buses, h, w = panel.entries.shape
            p = panel.variables.shape[1]
            t = w - p
            variables[index:index+buses, :p] = panel.variables
            boundary[index:index+buses, :t-1] = panel.boundary
            for j in range(buses):
                starts.append(start + j * h * w)
                offsets.append(panel.offset + j * h * t)
            heights.extend([h] * buses)
            pivots.extend([p] * buses)
            trailing.extend([t] * buses)
            max_height = max(max_height, pivot_limit + h - p)
            index += buses
            start += panel.entries.size
        return cls(np.concatenate([panel.entries.ravel() for panel in panels]),
                   np.asarray(starts, np.int32), np.asarray(offsets, np.int32), np.asarray(heights, np.int32),
                   np.asarray(pivots, np.int32), np.asarray(trailing, np.int32), variables, boundary, max_height)


def _front_tree(groups, row_columns):
    owner = np.empty(sum(map(len, groups)), np.int32)
    for index, variables in enumerate(groups):
        owner[variables] = index
    fronts = [_Front(variables, [], [], np.empty(0, np.int32), 0, 0) for variables in groups]
    for row, columns in enumerate(row_columns):
        fronts[int(owner[columns].min())].rows.append(row)

    for index, front in enumerate(fronts):
        columns = set()
        for row in front.rows:
            columns.update(row_columns[row])
        front.row_count = len(front.rows)
        for child_index in front.children:
            child = fronts[child_index]
            columns.update(child.boundary)
            front.row_count += child.row_count - len(child.variables)
            front.level = max(front.level, child.level + 1)
        columns.difference_update(front.variables)
        front.boundary = np.asarray(sorted(columns), dtype=np.int32)
        if columns:
            parent = int(owner[front.boundary].min())
            fronts[parent].children.append(index)
    return fronts


def _voltage_groups(rows, columns, variable_buses):
    n = len(variable_buses)
    if n <= 64:
        return [np.arange(n, dtype=np.int32)]
    buses, bus_of = np.unique(variable_buses, return_inverse=True)
    # A strictly diagonally dominant graph matrix gives a fill-reducing bus
    # order. Its factorization uses no voltage, admittance or injection values.
    graph = sp.csr_matrix((np.ones(len(rows)), (bus_of[rows], bus_of[columns])),
                          shape=(len(buses), len(buses)))
    graph = graph.maximum(graph.T)
    graph.data[:] = 1.0
    graph = (graph.T @ graph).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1.0
    laplacian = (sp.diags(np.asarray(graph.sum(axis=1)).ravel() + 1.0) - graph).tocsc()
    order = np.argsort(splu(laplacian, permc_spec="MMD_AT_PLUS_A",
                            diag_pivot_thresh=0, options={"SymmetricMode": True}).perm_c)
    coordinates = [[] for _ in buses]
    for coordinate, bus in enumerate(bus_of):
        coordinates[bus].append(coordinate)
    return [np.asarray(coordinates[bus], np.int32) for bus in order]


def _bucket_size(size):
    return 1 << (int(size) - 1).bit_length() if size else 0


def _pivot_panels(rows, columns, variable_buses, row_offsets):
    """Assemble independent fronts in elimination-tree order."""
    n = len(variable_buses)
    nnz = len(columns)
    row_columns = [columns[row_offsets[i]:row_offsets[i+1]] for i in range(n)]
    groups = _voltage_groups(rows, columns, variable_buses)
    bus_fronts = _front_tree(groups, row_columns)
    # Merge neighboring bus fronts so independent small subtrees can run
    # as dense panels. Keep a PV/PQ bus in one panel.
    for index, front in enumerate(bus_fronts):
        for child in sorted(front.children, key=lambda j: -bus_fronts[j].level):
            if len(groups[index]) + len(groups[child]) <= 32:
                groups[index] = np.concatenate((groups[child], groups[index]))
                groups[child] = np.empty(0, np.int32)
    fronts = _front_tree([group for group in groups if len(group)], row_columns)

    buckets = defaultdict(list)
    for index, front in enumerate(fronts):
        pivots = len(front.variables)
        key = (front.level, _bucket_size(pivots),
               _bucket_size(front.row_count - pivots), _bucket_size(len(front.boundary)))
        buckets[key].append(index)

    zero, one = nnz + n, nnz + n + 1
    offset = one + 1
    contributions = {}
    panels = []
    for (_, pivots, remaining, boundary_size), indices in sorted(buckets.items()):
        height = pivots + remaining
        width = pivots + boundary_size + 1
        entries = np.full((len(indices), height, width), zero, np.int32)
        variables = np.full((len(indices), pivots), n, np.int32)
        boundary = np.full((len(indices), boundary_size), n, np.int32)
        for slot, index in enumerate(indices):
            front = fronts[index]
            k, q = len(front.variables), len(front.boundary)
            variables[slot, :k] = front.variables
            boundary[slot, :q] = front.boundary
            column = dict(zip(front.variables, range(k)))
            column.update(zip(front.boundary, range(pivots, pivots + q)))
            # Insert identity pivots in the private workspace for smaller
            # panels. Real uneliminated rows then always start at 'pivots'.
            padding = np.arange(k, pivots)
            entries[slot, padding, padding] = one
            physical_row = np.r_[np.arange(k), np.arange(pivots, pivots + front.row_count - k)]
            for r, original in enumerate(front.rows):
                destinations = [column[c] for c in row_columns[original]]
                entries[slot, physical_row[r], destinations] = np.arange(row_offsets[original], row_offsets[original+1])
                entries[slot, physical_row[r], -1] = nnz + original
            filled = len(front.rows)
            for child in front.children:
                block = contributions.pop(child)
                child_columns = [column[c] for c in fronts[child].boundary] + [width - 1]
                target_rows = physical_row[filled:filled + len(block)]
                entries[slot][np.ix_(target_rows, child_columns)] = block
                filled += len(block)
            start = offset + (slot * height + pivots) * (boundary_size + 1)
            contribution_rows = front.row_count - k
            contributions[index] = (start
                + np.arange(contribution_rows, dtype=np.int32)[:, None] * (boundary_size + 1)
                + np.r_[np.arange(q, dtype=np.int32), np.int32(boundary_size)][None, :])
        panels.append(_Panel(entries, variables, boundary, offset))
        offset += len(indices) * height * (boundary_size + 1)
    return panels, offset


def _eliminate_columns(factors, permuted):
    """Solve the pivot equations and pass the remaining rows to their parent."""
    pivots = factors.shape[-1]
    diagonal = factors[..., :pivots, :]
    upper_rhs = jax.lax.linalg.triangular_solve(
        diagonal, permuted[..., :pivots, :], left_side=True, lower=True, unit_diagonal=True)
    contribution = permuted[..., pivots:, :] - factors[..., pivots:, :] @ upper_rhs
    weights = jax.lax.linalg.triangular_solve(diagonal, upper_rhs, left_side=True)
    return weights, contribution


def _pivot_front(front, pivot_count):
    """Eliminate pivot columns with partial row pivoting and carry the RHS."""
    factors, _, permutation = jax.lax.linalg.lu(front[..., :pivot_count])
    right = jnp.take_along_axis(front[..., pivot_count:], permutation[..., None], axis=-2)
    weights, contribution = _eliminate_columns(factors, right)
    return jnp.concatenate((weights, contribution), axis=-2)


@dataclass(frozen=True, eq=False)
class SparseLU:
    """Sparse LU for real grid equations with one or two coordinates per bus or conductor."""

    tree: _PivotTree | None
    dimension: int
    workspace_size: int
    variable_buses: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    row_groups: tuple[tuple[np.ndarray, np.ndarray], ...]

    @cached_property
    def bus_schur(self):
        # Fixed-Y recovery uses only the wider pivot tree.
        return BusSchur.from_pattern(self.rows, self.columns, self.variable_buses)

    @classmethod
    def from_pattern(cls, rows, columns, variable_buses):
        n = len(variable_buses)
        if n <= BusSchur.dense_limit:
            return cls(None, n, 0, variable_buses, rows, columns, ())
        row_lengths = np.bincount(rows, minlength=n)
        row_offsets = np.r_[np.int32(0), np.cumsum(row_lengths, dtype=np.int32)]
        # Equal-length CSR rows share one reduction shape for the error check.
        row_groups = []
        for length in np.unique(row_lengths):
            equations = np.flatnonzero(row_lengths == length).astype(np.int32)
            entries = row_offsets[equations, None] + np.arange(length, dtype=np.int32)
            row_groups.append((equations, entries))
        panels, offset = _pivot_panels(rows, columns, variable_buses, row_offsets)
        return cls(_PivotTree.pack(panels, n), n, offset, variable_buses, rows, columns, tuple(row_groups))

    def _checked_solution(self, coefficients, rhs, estimate):
        """Use wider row pivots when a bus-block solution fails any original equation."""
        if self.tree is None:
            return estimate
        products = coefficients * estimate[self.columns]
        group_checks = []
        for equations, entries in self.row_groups:
            terms = products[entries]
            row_rhs = rhs[equations]
            residual = jnp.abs(jnp.sum(terms, axis=-1) - row_rhs)
            scale = jnp.sum(jnp.abs(terms), axis=-1) + jnp.abs(row_rhs)
            group_checks.append(jnp.all(jnp.isfinite(scale) & (residual <= 1e-11 * scale)))
        accurate = jnp.all(jnp.stack(group_checks)) & jnp.all(jnp.isfinite(estimate))
        return apply_row_pivots(self.solve_pivoted, (coefficients, rhs), estimate, ~accurate)

    def prepare_repeated_rhs(self):
        """Reuse the operating-point factors and check each bus-block solve before wider pivoting."""
        factorize_blocks = self.bus_schur.prepare_repeated_rhs(len(self.columns))

        def factorize(coefficients):
            substitute = factorize_blocks(coefficients)

            def solve_rhs(rhs):
                estimate = substitute(rhs)
                return self._checked_solution(coefficients, rhs, estimate)

            return solve_rhs
        return factorize

    def solve(self, coefficients, rhs):
        """Solve a general right-hand side, expanding the pivot search when needed."""
        estimate = self.bus_schur.solve(coefficients, rhs)
        return self._checked_solution(coefficients, rhs, estimate)

    def solve_pivoted(self, coefficients, rhs):
        """Search every active equation for a pivot in each frontal column."""
        tree = self.tree
        if tree is None:
            return self.bus_schur.solve(coefficients, rhs)
        starts, offsets, heights, pivots, trailing = map(
            jnp.asarray, (tree.starts, tree.offsets, tree.heights, tree.pivots, tree.trailing),
        )
        assembly = jnp.asarray(tree.entries)
        all_variables, all_boundary = jnp.asarray(tree.variables), jnp.asarray(tree.boundary)
        count, max_pivots = all_variables.shape
        row = jnp.arange(tree.height)
        pivot_column = jnp.arange(max_pivots)
        column = jnp.arange(all_boundary.shape[1] + 1)
        initial = jnp.concatenate((coefficients, rhs, jnp.array([0., 1.], rhs.dtype)))
        storage = jnp.pad(initial, (0, self.workspace_size - initial.size))

        def eliminate(i, storage):
            h, p, t = heights[i], pivots[i], trailing[i]
            # Extend the private pivot panel with identity rows so all fronts
            # share one compiled shape. Uneliminated rows begin at max_pivots.
            r = jnp.where(row < p, row, row - (max_pivots - p))
            physical = (row < p) | ((row >= max_pivots) & (r < h))
            origin = starts[i] + r[:, None] * (p + t)
            left = storage[assembly[origin + pivot_column[None, :]]]
            artificial = (row[:, None] == pivot_column[None, :]) & (row[:, None] >= p)
            left = jnp.where(physical[:, None] & (pivot_column[None, :] < p), left, artificial)
            valid = physical[:, None] & (column[None, :] < t)
            right = jnp.where(valid, storage[assembly[origin + p + column[None, :]]], 0.)
            eliminated = _pivot_front(jnp.concatenate((left, right), axis=1), max_pivots)
            destination = offsets[i] + r[:, None] * t + column[None, :]
            return storage.at[jnp.where(valid, destination, storage.size)].set(eliminated, mode="drop")

        storage = jax.lax.fori_loop(0, count, eliminate, storage)
        def substitute(step, solution):
            i = count - 1 - step
            t = trailing[i]
            start = offsets[i] + pivot_column * t
            weights = storage[start[:, None] + column[None, :-1]]
            boundary = solution[all_boundary[i]]
            x = storage[start + t - 1] - jnp.sum(jnp.where(column[:-1] < t-1, weights * boundary, 0.), axis=1)
            dest = all_variables[i]
            return solution.at[jnp.where(dest < self.dimension, dest, solution.size)].set(x, mode="drop")
        zero = jnp.zeros(self.dimension + 1, rhs.dtype)
        return jax.lax.fori_loop(0, count, substitute, zero)[:-1]


def apply_row_pivots(solve_one, inputs, estimates, needs_pivots):
    """Run the wider row search only for rejected systems, including nested vmaps."""
    @jax.custom_batching.custom_vmap
    def repair(args, answers, flags):
        if flags.ndim == 0:
            return jax.lax.cond(flags, lambda: solve_one(*args), lambda: answers)

        def flatten(x):
            return x.reshape((flags.size,) + x.shape[flags.ndim:])

        flat_args = tuple(flatten(arg) for arg in args)
        flat_answers = flatten(answers)
        def correct_all():
            indices = jnp.nonzero(flags.reshape(-1), size=flags.size)[0]
            def correct(i, current):
                member = indices[i]
                solved = solve_one(*(arg[member] for arg in flat_args))
                return current.at[member].set(solved)
            return jax.lax.fori_loop(0, jnp.count_nonzero(flags), correct, flat_answers)
        solved = jax.lax.cond(jnp.any(flags), correct_all, lambda: flat_answers)
        return solved.reshape(answers.shape)

    @repair.def_vmap
    def repair_batch(size, batched, args, answers, flags):
        def expand(x, mapped):
            return x if mapped else jnp.broadcast_to(x, (size,) + x.shape)
        operands = jax.tree.map(expand, (args, answers, flags), tuple(batched))
        return repair(*operands), True

    return repair(inputs, estimates, needs_pivots)
