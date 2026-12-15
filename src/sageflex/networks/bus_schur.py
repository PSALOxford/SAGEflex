"""Eliminate independent buses in a sparse AC Jacobian or its transpose."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse

from . import elimination
from .elimination import DENSE_CEILING, PANEL, WORK_LIMIT, EliminationPlan


# Each extra column extends the dependency chain in the compiled solve.
UNROLLED_ORDER = 8


def _back_substitute(upper, load):
    """Solve U x = y for a short (d, d) upper factor and (d,) load.

    Each column updates all remaining equations at once. Return x (d,).
    """
    solution = []
    for k in reversed(range(load.size)):
        x = load[k] / upper[k, k]
        solution.append(x)
        load = load[:k] - upper[:k, k] * x
    return jnp.stack(solution[::-1])


def solve_initial_lu(factors, permutation, load):
    """Return the first Newton correction (d,) from the fixed Jacobian.

    The (d, d) array holds L and U. Apply the (d,) row permutation to
    the (d,) mismatch. Only L has an implicit unit diagonal.
    """
    load = load[permutation]
    transformed = []
    for k in range(load.size):
        y = load[0]
        transformed.append(y)
        load = load[1:] - factors[k + 1:, k] * y
    return _back_substitute(factors, jnp.stack(transformed))


def solve_augmented(matrix, load):
    """Solve one pivoted system by including the load in the LU panel.

    For a nonsingular matrix (d, d), append the (d,) load as a column.
    The added last row cannot pivot into the first d columns. The upper
    factor contains the transformed load. Return the (d,) solution.
    """
    order = load.size
    panel = jnp.concatenate((matrix, load[:, None]), axis=1)
    last = jnp.eye(1, order + 1, k=order, dtype=matrix.dtype)
    factors, _, _ = jax.lax.linalg.lu(jnp.concatenate((panel, last), axis=0))
    if order <= UNROLLED_ORDER:
        return _back_substitute(factors[:-1, :-1], factors[:-1, -1])
    return jax.lax.linalg.triangular_solve(
        factors[:-1, :-1], factors[:-1, -1:], left_side=True, lower=False,
    )[:, 0]


@jax.custom_jvp
def solve_boundary_columns(matrix, rhs):
    """Solve a local system for the load and all boundary couplings.

    The matrix has shape (..., p, p). Both the right hand sides and the
    solution have shape (..., p, w). Pivot the rows of each panel once.
    Scale each column of U so that both triangular solves have unit
    diagonals. The final row scaling restores the original variables.
    """
    factors, _, permutation = jax.lax.linalg.lu(matrix)
    loads = jnp.take_along_axis(rhs, permutation[..., None], axis=-2)
    lower = jax.lax.linalg.triangular_solve(
        factors, loads, left_side=True, lower=True, unit_diagonal=True,
    )
    inverse_diagonal = 1. / jnp.diagonal(factors, axis1=-2, axis2=-1)
    unit_upper = factors * inverse_diagonal[..., None, :]
    scaled = jax.lax.linalg.triangular_solve(
        unit_upper, lower, left_side=True, lower=False, unit_diagonal=True,
    )
    return inverse_diagonal[..., :, None] * scaled


@solve_boundary_columns.defjvp
def _boundary_response(primals, tangents):
    """Differentiate A X = B for A (..., p, p) and B, X (..., p, w).

    Return X and its change with the same shape as B. Use the original
    equations so the derivative does not depend on the pivot scaling.
    """
    matrix, rhs = primals
    d_matrix, d_rhs = tangents
    response = solve_boundary_columns(matrix, rhs)
    return response, jnp.linalg.solve(matrix, d_rhs - d_matrix @ response)


def solve_core_sections(matrix, load, sections):
    """Solve the last (d, d) system for a (d,) load and return d corrections.

    The (m, p) interior indices select m independent blocks of width at
    most p. Use identity rows for empty positions. All blocks contribute
    to one system on the s boundary indices.
    """
    interior, boundary = sections
    active = interior >= 0
    index = np.maximum(interior, 0)
    rows = index[:, :, None]
    columns = index[:, None, :]
    identity = jnp.eye(index.shape[1], dtype=matrix.dtype)
    diagonal = jnp.where(active[:, :, None] & active[:, None, :], matrix[rows, columns], identity)
    right = jnp.concatenate((matrix[rows, boundary], load[index][..., None]), axis=-1)
    left = jnp.where(active[:, None, :], matrix[boundary[:, None], columns], 0.)
    response = solve_boundary_columns(diagonal, jnp.where(active[:, :, None], right, 0.))
    border = matrix[boundary[:, None], boundary]
    reduced = jnp.column_stack((border, load[boundary])) - jnp.sum(left @ response, axis=0)
    solve = solve_augmented if len(boundary) <= BusSchur.dense_limit else jnp.linalg.solve
    exterior = solve(reduced[:, :-1], reduced[:, -1])
    local = response[:, :, -1] - response[:, :, :-1] @ exterior
    restore = np.argsort(np.r_[boundary, interior.ravel()])[-len(load):]
    return jnp.concatenate((exterior, local.ravel()))[restore]


@dataclass(frozen=True)
class _BusPattern:
    diagonal: np.ndarray
    right: np.ndarray
    left: np.ndarray
    update: np.ndarray
    boundary: np.ndarray
    variables: np.ndarray


@dataclass(frozen=True)
class _BusLayer:
    diagonal: np.ndarray
    right: np.ndarray
    coupling: np.ndarray
    entries: np.ndarray
    target: np.ndarray
    retained: np.ndarray | None
    boundary: np.ndarray
    new_coordinates: np.ndarray
    panel_batch: int | None
    group_products: bool

    def scalar_products(self):
        """Locate the two factors of each stored Schur contribution.

        For m contributions and p coordinates per pivot, return the (m, p)
        coupling slots and the (m,) indices into each row of the response.
        """
        width = self.right.shape[-1]
        shape = (*self.coupling.shape[:2], width)
        bus, row, col = np.unravel_index(self.entries, shape)
        return self.coupling[bus, row], (bus * width + col).astype(np.int32)

    def grouped_products(self):
        """List the products that contribute to each of k Schur entries.

        The (k, h) index array has one column per contribution, up to the
        maximum h. Missing products use the last slot, which holds zero.
        The (k,) output indices also include the reduced load.
        """
        starts = np.flatnonzero(np.r_[True, self.target[1:] != self.target[:-1]])
        counts = np.diff(np.r_[starts, self.target.size])
        rank = np.arange(self.target.size) - np.repeat(starts, counts)
        size = self.coupling.shape[0] * self.coupling.shape[1] * self.right.shape[-1]
        terms = np.full((len(starts), counts.max()), size, np.int32)
        terms[np.repeat(np.arange(len(starts)), counts), rank] = self.entries
        return terms, self.target[starts]


@dataclass(frozen=True)
class _RhsLayer:
    pivot: np.ndarray
    retained: np.ndarray | None
    target: np.ndarray
    member: np.ndarray
    rhs_left: np.ndarray
    matrix_left: np.ndarray
    matrix_weight: np.ndarray
    matrix_target: np.ndarray


@dataclass(frozen=True, eq=False)
class FactoredUpdate:
    """Use stored coefficients and response columns for a new right hand side."""

    slots: _RhsLayer
    layer: _BusLayer
    diagonal: jax.Array
    weights: jax.Array
    left: jax.Array

    def eliminate(self, rhs):
        layout, left = self.slots, self.left
        local = solve_bus_block(self.diagonal, rhs[layout.pivot][..., None])[..., 0]
        delta = -(left[:, 0] * local[layout.member, 0] + left[:, 1] * local[layout.member, 1])
        if layout.retained is not None:
            rhs = jnp.pad(rhs[layout.retained], (0, 1))
        return rhs.at[layout.target].add(delta, indices_are_sorted=True), local

    def recover(self, solution, local):
        boundary = solution[self.layer.boundary][:, None, :]
        interior = local - jnp.sum(self.weights * boundary, axis=-1)
        return jnp.concatenate((solution, interior.reshape(-1)[self.layer.new_coordinates]))


@dataclass(frozen=True, eq=False)
class GlobalUpdate:
    """Index one independent level into the current [A | b] storage."""

    layer: _BusLayer
    panel: np.ndarray | None
    operands: tuple
    grouped: bool

    def eliminate(self, system):
        """Solve D [W | y] = [E | b_I] and add -C [W | y] to global slots."""
        storage, padding = system
        layer = self.layer
        if self.panel is not None:
            panel = storage[self.panel]
            weights = solve_bus_block(panel[:, :, :2], panel[:, :, 2:])
        else:
            weights = solve_bus_phases(storage[layer.diagonal], storage[layer.right])
        if self.grouped:
            terms, targets = self.operands
            left = storage[layer.coupling]
            if left.shape[-1] == 2:
                products = left[:, :, :1] * weights[:, :1] + left[:, :, 1:] * weights[:, 1:]
            else:
                products = left @ weights
            delta = -jnp.sum(jnp.append(products.ravel(), 0.)[terms], axis=1)
        else:
            targets = layer.target
            rows, weight = self.operands
            delta = -sum(storage[rows[:, k]] * weights[:, k].reshape(-1)[weight]
                         for k in range(weights.shape[1]))
        if layer.retained is not None:
            storage = jnp.concatenate((storage[layer.retained], padding))
        storage = storage.at[targets].add(delta, indices_are_sorted=True, unique_indices=self.grouped)
        return (storage, padding), weights

    def recover(self, solution, weights):
        """Append only the physical coordinates in y - W x_R."""
        interior = weights[..., -1] - jnp.sum(
            weights[..., :-1] * solution[self.layer.boundary][:, None, :], axis=-1)
        return jnp.concatenate((solution, interior.reshape(-1)[self.layer.new_coordinates]))


def augmented_entries(coefficients, rhs):
    """Append the load and two padding constants to the CSR values."""
    padding = jnp.array([1., 0.], rhs.dtype)
    return jnp.concatenate((coefficients, rhs, padding)), padding


@dataclass(frozen=True, eq=False)
class BusSchur:
    """Symbolic slots for independent PV, PQ and three-phase bus pivots."""

    dense_limit = PANEL
    # A thin wave saves too little dense work to pay for another reduction.
    dense_ceiling = DENSE_CEILING

    layers: tuple[_BusLayer, ...]
    coordinates: np.ndarray
    core_matrix: np.ndarray
    core_rhs: np.ndarray
    n: int
    next_layer_batch: int | None
    peak_product_entries: int
    core_sections: tuple[np.ndarray, np.ndarray] | None

    @property
    def schur_products(self):
        """Estimate scalar multiplications in Schur updates and the final LU.

        Each Schur update uses one product per pivot coordinate. The last
        d equations add about d³/3 products. Exclude local pivot solves.
        """
        updates = sum(layer.target.size * layer.right.shape[1] for layer in self.layers)
        return updates + self.core_rhs.size**3 / 3

    @classmethod
    def from_tree(cls, rows, columns, n, tree, phases=1):
        """Allocate directed slots for each greedy block and its Schur fill."""
        block = 2 * phases
        slots = {}
        def slot(i, j):
            return slots.setdefault((i, j), len(slots))

        original = np.asarray([slot(i, j) for i, j in zip(rows, columns, strict=True)], np.int32)
        for i in range(n):
            slot(i, n)
        layers = []
        for pivots, boundaries in tree.levels:
            width = max(map(len, boundaries))
            count_buses = len(pivots)
            diagonal = np.full((count_buses, block, block), -1, np.int32)
            right = np.full((count_buses, block, width + 1), -1, np.int32)
            left = np.full((count_buses, width, block), -1, np.int32)
            update = np.full((count_buses, width, width + 1), -1, np.int32)
            boundary = np.full((count_buses, width), n, np.int32)
            interior = np.full((count_buses, block), n, np.int32)
            for h, (local, adjacent) in enumerate(zip(pivots, boundaries, strict=True)):
                d = len(adjacent)
                boundary[h, :d] = adjacent
                interior[h, :len(local)] = local
                for k, i in enumerate(local):
                    for l, j in enumerate(local):
                        diagonal[h, k, l] = slot(i, j)
                    right[h, k, :d] = [slot(i, j) for j in adjacent]
                    right[h, k, -1] = slot(i, n)
                if len(local) == 1:
                    diagonal[h, 1, 1] = -2  # Private identity for a PV bus.
                for t, i in enumerate(adjacent):
                    left[h, t, :len(local)] = [slot(i, j) for j in local]
                    update[h, t, :d] = [slot(i, j) for j in adjacent]
                    update[h, t, -1] = slot(i, n)
            layers.append(_BusPattern(diagonal, right, left, update, boundary, interior))
        core = tree.core
        matrix = np.asarray([[slot(i, j) for j in core] for i in core], np.int32).reshape(len(core), len(core))
        core_rhs = np.asarray([slot(i, n) for i in core], np.int32)
        return cls._pack_layers(layers, original, core, matrix, core_rhs, len(slots), n,
                                tree.next_batch, tree.sections)

    @classmethod
    def _pack_layers(cls, patterns, original, core, matrix, core_rhs, slots, n, next_layer_batch, sections):
        """Assign slots to all entries of the reduced systems.

        The pattern list gives the bus pivots in elimination order. The
        (d, d) matrix and (d,) core_rhs index the last d equations. Return
        the layers and the permutation that restores the n unknowns.
        next_layer_batch is the minimum batch for one more layer. It is
        None when more work in parallel cannot justify another layer.
        """
        last_read = np.full(slots + 2, -1, np.int32)
        for i, layer in enumerate(patterns):
            for indices in (layer.diagonal, layer.left, layer.right):
                last_read[indices] = i
        last_read[matrix] = last_read[core_rhs] = len(patterns)
        position = np.full(slots + 2, len(original) + n + 1, np.int32)
        position[original] = np.arange(len(original))
        position[len(original):len(original) + n] = len(original) + np.arange(n)
        position[-2] = len(original) + n

        # During substitution, the vector grows from the separator toward the
        # leaves. Coordinate zero in this private buffer denotes missing padding.
        known = np.zeros(n + 1, np.int32)
        known[core] = np.arange(1, len(core) + 1)
        size = len(core) + 1
        substitution = []
        for layer in reversed(patterns):
            real = np.flatnonzero(layer.variables.ravel() != n).astype(np.int32)
            substitution.append((known[layer.boundary], real))
            known[layer.variables.ravel()[real]] = size + np.arange(len(real))
            size += len(real)
        layers = []
        capacity = 0
        peak_product_entries = 0
        for i, layer in enumerate(patterns):
            bus, row, col = np.nonzero(layer.update >= 0)
            dest = layer.update[bus, row, col]
            order = np.argsort(dest, kind="stable")
            bus, row, col, dest = (idx[order] for idx in (bus, row, col, dest))
            next_slots = np.flatnonzero(last_read[:slots] > i)
            # The first reduction allocates the fill. Reuse its slots until
            # half are dead. Successive copies then form a geometric series.
            compact = i == 0 or 2 * len(next_slots) <= capacity
            targets = np.searchsorted(next_slots, dest).astype(np.int32) if compact else position[dest]
            # The padded product array can exceed the range of its sparse slots.
            index_type = np.int32 if layer.update.size <= 2**31 else np.int64
            entries = np.ravel_multi_index((bus, row, col), layer.update.shape).astype(index_type, copy=False)
            boundary, real = substitution.pop()
            # A panel row contains two pivot entries and w right-hand sides.
            # Per bus we read or write 4 + 4w scalars and use 5 + 6w operations.
            count, _, width = layer.right.shape
            work = count * (9 + 10 * width)
            pack_rows = layer.diagonal.shape[1] == 2 and count >= width + 2
            panel_batch = WORK_LIMIT // work + 1 if pack_rows else None
            # The sort above makes contributions to each coefficient consecutive.
            # Store one index per product. Construct the padded rows only when used.
            pivots = layer.diagonal.shape[1]
            group_products = False
            if pivots > 2 or np.any(targets[1:] == targets[:-1]):
                limits = np.flatnonzero(np.r_[True, targets[1:] != targets[:-1], True])
                height = int(np.diff(limits).max()) if targets.size else 0
                padded = (len(limits) - 1) * height
                entries_needed = layer.left.size + layer.right.size + max(layer.update.size, padded)
                peak_product_entries = max(peak_product_entries, entries_needed)
                group_products = height > 0 and entries_needed <= WORK_LIMIT
            layers.append(_BusLayer(
                position[layer.diagonal], position[layer.right], position[layer.left], entries, targets,
                position[next_slots] if compact else None, boundary, real, panel_batch, group_products,
            ))
            if not compact:
                continue
            capacity = len(next_slots)
            position[:] = len(next_slots) + 1
            position[next_slots] = np.arange(len(next_slots))
            position[-2] = len(next_slots)
        return cls(tuple(layers), known[:n], position[matrix], position[core_rhs],
                   n, next_layer_batch, peak_product_entries, sections)

    def layout(self, batch_size):
        """Freeze row packing and product indices before tracing numerical work."""
        updates = []
        for layer in self.layers:
            panel = None
            if layer.panel_batch is not None and batch_size >= layer.panel_batch:
                panel = np.concatenate((layer.diagonal, layer.right), axis=2)
            grouped = layer.group_products and batch_size * self.peak_product_entries <= WORK_LIMIT
            operands = layer.grouped_products() if grouped else layer.scalar_products()
            updates.append(GlobalUpdate(layer, panel, operands, grouped))
        return EliminationPlan(tuple(updates), self.solve_core, self.coordinates)

    def solve_core(self, system):
        """Solve the last block and reserve index zero for padded neighbours."""
        storage, _ = system
        matrix, load = storage[self.core_matrix], storage[self.core_rhs]
        order = self.core_rhs.size
        if not order:
            core = load[:0]
        elif order <= self.dense_limit:
            core = solve_augmented(matrix, load)
        elif self.core_sections is not None:
            core = solve_core_sections(matrix, load, self.core_sections)
        else:
            core = jnp.linalg.solve(matrix, load)
        return jnp.pad(core, (1, 0))

    def solve(self, coefficients, rhs, *, batch_size=1):
        return self.layout(batch_size).solve(augmented_entries(coefficients, rhs))

    def prepare_repeated_rhs(self, coefficient_count):
        """Bind repeated solves for a conductor plan with two coordinates per pivot.

        The KCL adjoint and its residual correction have the same matrix.
        The returned function factors the (coefficient_count,) entries
        once. Its solve maps each new (n,) RHS to an (n,) solution.
        """
        live_rhs = np.r_[np.full(coefficient_count, -1, np.int32),
                         np.arange(self.n, dtype=np.int32), np.int32(-1), np.int32(-1)]
        maps = []
        for layer in self.layers:
            width = layer.right.shape[-1]
            left, weight = layer.scalar_products()
            rhs_update = (weight % width) == width - 1
            if layer.retained is None:
                retained = None
                new_rhs = live_rhs
            else:
                retained = live_rhs[layer.retained]
                is_rhs = retained >= 0
                new_rhs = np.full(len(retained) + 2, -1, np.int32)
                new_rhs[np.flatnonzero(is_rhs)] = np.arange(is_rhs.sum(), dtype=np.int32)
                retained = retained[is_rhs]
            pivot = live_rhs[layer.right[..., -1]]
            pivot = np.where(pivot >= 0, pivot, live_rhs.max() + 1)
            weights = weight[~rhs_update]
            maps.append(_RhsLayer(
                pivot, retained, new_rhs[layer.target[rhs_update]],
                weight[rhs_update] // width, left[rhs_update], left[~rhs_update],
                weights // width * (width - 1) + weights % width, layer.target[~rhs_update],
            ))
            live_rhs = new_rhs
        core_rhs = live_rhs[self.core_rhs]

        def factorize(coefficients):
            padding = jnp.array([1., 0.], coefficients.dtype)
            storage = jnp.concatenate((coefficients, jnp.zeros(self.n, coefficients.dtype), padding))
            factors = []
            for layer, layout in zip(self.layers, maps, strict=True):
                diagonal = storage[layer.diagonal]
                weights = solve_bus_block(diagonal, storage[layer.right[..., :-1]])
                left = storage[layout.matrix_left]
                delta = -(left[:, 0] * weights[:, 0].reshape(-1)[layout.matrix_weight]
                          + left[:, 1] * weights[:, 1].reshape(-1)[layout.matrix_weight])
                factors.append(FactoredUpdate(layout, layer, diagonal, weights, storage[layout.rhs_left]))
                if layer.retained is not None:
                    storage = jnp.concatenate((storage[layer.retained], padding))
                storage = storage.at[layout.matrix_target].add(delta, indices_are_sorted=True)
            if core_rhs.size:
                core_lu = jsl.lu_factor(storage[self.core_matrix])

            def solve_core(reduced):
                core = jsl.lu_solve(core_lu, reduced[core_rhs]) if core_rhs.size else reduced[:0]
                return jnp.pad(core, (1, 0))

            plan = EliminationPlan(tuple(factors), solve_core, self.coordinates)

            def solve_rhs(rhs):
                return plan.solve(jnp.pad(rhs, (0, 1)))
            return solve_rhs
        return factorize


def global_layout(rows, columns, labels, retained=(), *, phases=1, batch_size=1):
    """Plan only global assembly for a variable matrix in CSR order."""
    tree, _ = elimination.greedy_tree(rows, columns, labels, retained, phases=phases, batch_size=batch_size)
    return BusSchur.from_tree(rows, columns, len(labels), tree, phases)


def solve_bus_phases(block, rhs):
    """Solve independent real KCL panels (g, 2p, 2p) against (g, 2p, w).

    Return (g, 2p, w) responses for g buses with p phases and w columns.
    Pivot on one phase at a time. Eliminate its two coordinates from the
    remaining equations, then recover them by back substitution.
    """
    if block.shape[1] == 2:
        return solve_bus_block(block, rhs)
    panel = jnp.concatenate((block[:, :, 2:], rhs), axis=2)
    top = solve_bus_block(block[:, :2, :2], panel[:, :2])
    bottom = panel[:, 2:] - (block[:, 2:, :1] * top[:, :1] + block[:, 2:, 1:2] * top[:, 1:])
    size = block.shape[1] - 2
    remaining = solve_bus_phases(bottom[:, :, :size], bottom[:, :, size:])
    response = top[:, :, size:] - sum(top[:, :, j:j+1] * remaining[:, j:j+1] for j in range(size))
    return jnp.concatenate((response, remaining), axis=1)


def solve_bus_block(block, rhs):
    """Solve (..., 2, 2) voltage blocks for (..., 2, w) right-hand sides.

    Return the (..., 2, w) solutions after partial row pivoting.
    """
    swap = jnp.abs(block[..., 0, 0]) < jnp.abs(block[..., 1, 0])
    top = jnp.where(swap[..., None], block[..., 1, :], block[..., 0, :])
    bottom = jnp.where(swap[..., None], block[..., 0, :], block[..., 1, :])
    first = jnp.where(swap[..., None], rhs[..., 1, :], rhs[..., 0, :])
    second = jnp.where(swap[..., None], rhs[..., 0, :], rhs[..., 1, :])
    first_inverse = 1. / top[..., 0]
    multiplier = bottom[..., 0] * first_inverse
    second_inverse = 1. / (bottom[..., 1] - multiplier * top[..., 1])
    y = (second - multiplier[..., None] * first) * second_inverse[..., None]
    x = (first - top[..., 1, None] * y) * first_inverse[..., None]
    return jnp.stack((x, y), axis=-2)


def _response_layers(plan, tree):
    """Group elimination pivots for the fixed initial Jacobian.

    Use the bus plan or the nested dissection tree. Return the inverse
    coordinate permutation (n,). For a layer of m buses, the three
    arrays (m,) give pivot sizes, parent slots and boundary sizes.
    Slots count from the dense root. A parent in the root needs no slot.
    """
    if tree is None:
        layers = []
        for layer in plan.layers:
            sizes = np.bincount(layer.new_coordinates // 2)
            parents = layer.boundary.max(axis=1, initial=0)
            degrees = np.count_nonzero(layer.boundary, axis=1)
            layers.append((sizes, parents, degrees))
        return plan.n - plan.coordinates, layers

    coordinates, neighbors, levels = tree
    sizes = np.array([len(bus) for bus in coordinates])
    degrees = np.array([sum(sizes[j] for j in adj) for adj in neighbors], np.int64)
    rank = np.empty(sizes.sum(), np.int32)
    for bus, level in zip(coordinates, levels, strict=True):
        rank[bus] = level
    order = np.argsort(rank, kind="stable")
    restore = np.empty_like(rank)
    restore[order] = np.arange(len(order))

    # The first later neighbour receives the contributions of the subtree.
    groups = np.split(np.argsort(levels, kind="stable"), np.cumsum(np.bincount(levels))[:-1])
    slots = np.zeros(len(levels) + 1, np.int32)
    remaining = len(order)
    for group in groups[:-1]:
        remaining -= sizes[group].sum()
        slots[group] = remaining + np.cumsum(sizes[group])
    parents = slots[[adj[0] if adj else -1 for adj in neighbors]]
    return restore, [(sizes[g], parents[g], degrees[g]) for g in groups[:-1]]


def _response_stages(layers, n, budget):
    """Group consecutive layers of the n-coordinate Jacobian into stages.

    Each layer gives the pivot sizes, parent slots and boundary sizes.
    Return the stage widths or an empty tuple if the maps exceed the
    storage budget. Each component with p internal and q boundary
    coordinates needs p^2 + 2pq entries. The root needs its order squared.
    """
    widths = [int(size.sum()) for size, _, _ in layers]
    depth = len(widths)
    remaining = n - np.cumsum([0] + widths)
    lengths = np.repeat(np.arange(1, depth + 1), widths)
    # Bound the working arrays before allocating the table for all cuts.
    if (depth + 1)**2 > budget or lengths.sum() + depth > budget:
        return ()
    # A pivot in layer k has k possible starts for its current stage.
    # Each start needs the size and map cost of the child components.
    offsets = np.r_[np.cumsum(np.pad(lengths, (0, remaining[-1])))[::-1], 0]
    pending = np.zeros((offsets[0] + depth, 2), np.int64)
    cost = np.zeros((depth + 1, depth + 1), np.int64)
    for stop, (sizes, parents, degrees) in enumerate(layers, 1):
        slots = remaining[stop] + np.cumsum(sizes)
        starts = np.arange(stop)
        local = pending[offsets[slots, None] + starts]
        local[:, :, 0] += sizes[:, None]
        size = local[:, :, 0]
        # Replace the maps of the children by the map of their union.
        joined = size * (size + 2 * degrees[:, None])
        cost[:stop, stop] = cost[:stop, stop - 1] + (joined - local[:, :, 1]).sum(axis=0)
        local[:, :, 1] = joined
        np.add.at(pending, offsets[parents, None] + starts, local)

    # For each stage count, prefix[j] is the minimum cost up to layer j.
    # Visit j in reverse order to read the costs for one fewer stage.
    prefix = np.full(depth + 1, np.iinfo(np.int64).max // 2, np.int64)
    prefix[0] = 0
    cuts: list[tuple[int, ...]] = [()] * (depth + 1)
    best = n**2, ()
    for count in range(1, depth + 1):
        for stop in range(depth, count - 1, -1):
            choices = prefix[count - 1:stop] + cost[count - 1:stop, stop]
            last = count - 1 + int(choices.argmin())
            prefix[stop] = prefix[last] + cost[last, stop]
            cuts[stop] = cuts[last] + (int(remaining[last] - remaining[stop]),)
            best = min(best, (int(prefix[stop] + remaining[stop]**2), cuts[stop]))
        if count >= 2 and best[0] <= budget:
            break
    return best[1] if best[0] <= budget else ()


def _response_matrix(blocks, shape):
    """Store disjoint voltage response blocks in one sparse matrix of shape (m, n).

    Each group has row and column indices (g, p) and (g, q), and coefficients
    (g, p, q). Negative indices mark padding used only during factorization.
    """
    indices, coefficients = [], []
    for rows, columns, block in blocks:
        i, j = np.broadcast_arrays(rows[:, :, None], columns[:, None, :])
        keep = (i >= 0) & (j >= 0)
        indices.append(np.column_stack((i[keep], j[keep])))
        coefficients.append(block.ravel()[np.flatnonzero(keep)])
    coordinates = np.concatenate(indices)
    order = np.lexsort((coordinates[:, 1], coordinates[:, 0]))
    entries = jnp.concatenate(coefficients)[order]
    return jsparse.BCOO((entries, jnp.asarray(coordinates[order], jnp.int32)),
                        shape=shape, indices_sorted=True, unique_indices=True)


def _first_stage(slots, entries, width, panel_budget):
    """Eliminate the first p = width coordinates of a fixed (n, n) Jacobian.

    The sparse slot numbers index entries (nnz + 1,), with zero for an
    absent coefficient. Return the reduced slots and entries plus a load
    map (n, p) and a boundary response (p, n - p). Skip a stage if
    the padded panels would exceed the coefficient budget.
    """
    n = slots.shape[0]
    graph = slots.astype(bool)
    count, labels = sp.csgraph.connected_components(graph[:width, :width], directed=False)
    members = sp.csr_matrix((np.ones(width, bool), (labels, np.arange(width))), shape=(count, width))
    links = members @ graph[:width, width:].maximum(graph[width:, :width].T)
    # The largest boundary sets the padded panel width in each size group.
    sizes = np.diff(members.indptr)
    degrees = np.diff(links.indptr)
    powers = np.ceil(np.log2(sizes)).astype(int)
    max_degree = np.zeros(powers.max() + 1, int)
    np.maximum.at(max_degree, powers, degrees)
    if np.sum((2**powers + max_degree[powers])**2) > panel_budget:
        return None

    reduced = graph[width:, width:].maximum(links.T @ links).tocsr()
    reduced.sort_indices()
    row, col = reduced.nonzero()
    initial = np.asarray(slots[width + row, width + col]).ravel()
    reduced = reduced.astype(np.int32)
    reduced.data[:] = np.arange(1, reduced.nnz + 1)

    # Each component touches only its own boundary. Pad the local solves
    # to powers of two and discard the padding before storing the maps.
    forward, recovery, targets, changes = [], [], [], []
    for level in np.unique(powers):
        group = np.flatnonzero(powers == level)
        p, q = 2**int(level), int(max_degree[level])
        inside = np.full((len(group), p), -1, np.int32)
        edge = np.full((len(group), q), -1, np.int32)
        for k, node in enumerate(group):
            inside[k, :sizes[node]] = members.indices[members.indptr[node]:members.indptr[node + 1]]
            edge[k, :degrees[node]] = links.indices[links.indptr[node]:links.indptr[node + 1]]
        indices = np.column_stack((inside, np.where(edge < 0, -1, width + edge)))
        i, j = np.broadcast_arrays(indices[:, :, None], indices[:, None, :])
        keep = (i >= 0) & (j >= 0)
        lookup = np.zeros(i.shape, np.int32)
        lookup[keep] = np.asarray(slots[i[keep], j[keep]]).ravel()
        block = entries[lookup]

        # D = A_II^{-1}, L = -A_BI D, R = -D A_IB, S = A_BB + A_BI R.
        diagonal = block[:, :p, :p] + (inside < 0)[:, :, None] * jnp.eye(p, dtype=entries.dtype)
        response = jnp.linalg.inv(diagonal)
        incoming = block[:, p:, :p]
        left = -incoming @ response
        right = -response @ block[:, :p, p:]
        # Correct the boundary response once before all loads reuse it.
        right -= response @ (block[:, :p, p:] + diagonal @ right)
        forward.append((indices, inside, jnp.concatenate((response, left), axis=1)))
        recovery.append((inside, edge, right))
        if q:
            valid = keep[:, p:, p:]
            r, c = i[:, p:, p:][valid] - width, j[:, p:, p:][valid] - width
            targets.append(np.asarray(reduced[r, c]).ravel())
            changes.append((incoming @ right).ravel()[np.flatnonzero(valid)])
    updated = jnp.pad(entries[initial], (1, 0))
    if changes:
        updated = updated.at[np.concatenate(targets)].add(jnp.concatenate(changes))
    return reduced, updated, (_response_matrix(forward, (n, width)),
                              _response_matrix(recovery, (width, n - width)))


class ResponseMap(NamedTuple):
    """The two sparse maps of a fixed initial linearisation."""
    forward: jsparse.BCOO
    backward: jsparse.BCOO

    def eliminate(self, load):
        p = self.forward.shape[1]
        response = self.forward @ load[:p]
        interior = response[:p]
        return load[p:] + response[p:], interior

    def recover(self, solution, interior):
        return jnp.concatenate((interior + self.backward @ solution, solution))


def _first_correction(order, restore, stages, root, mismatch):
    """Use the same sweeps with precomputed maps for the initial mismatch."""
    plan = EliminationPlan(stages, lambda load: root @ load, restore)
    return plan.solve(mismatch[order])


def prepare_first_response(plan, tree, matrix, budget, coefficients):
    """Bind the initial Jacobian coefficients (nnz,) to a solve (n,) -> (n,).

    The bus plan or dissection tree sets the order for the (n, n) matrix.
    The budget counts map coefficients. Each stage can use twice this
    number of panel entries to include the boundary blocks and padding.
    """
    n = matrix.dimension
    if tree is not None:
        _, _, levels = tree
        if (int(levels.max()) + 1)**2 > budget:
            return None
    restore, layers = _response_layers(plan, tree)
    widths = _response_stages(layers, n, budget)
    if not widths:
        return None
    order = np.argsort(restore).astype(np.int32)
    slots = sp.csr_matrix((np.arange(1, matrix.rows.size + 1, dtype=np.int32),
                           (restore[matrix.rows], restore[matrix.columns])), shape=(n, n))
    entries = jnp.pad(coefficients, (1, 0))
    stages = []
    for width in widths:
        stage = _first_stage(slots, entries, width, 2 * budget)
        if stage is None:
            return None
        slots, entries, maps = stage
        stages.append(ResponseMap(*maps))
    root = jnp.linalg.inv(entries[slots.toarray()])
    return jax.tree_util.Partial(_first_correction, order, restore, tuple(stages), root)
