"""Independent PV/PQ bus elimination for a sparse Newton Jacobian."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np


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
    left: np.ndarray
    weight: np.ndarray
    target: np.ndarray
    retained: np.ndarray
    boundary: np.ndarray
    new_coordinates: np.ndarray


@dataclass(frozen=True)
class _RhsLayer:
    pivot: np.ndarray
    retained: np.ndarray
    target: np.ndarray
    member: np.ndarray
    rhs_left: np.ndarray
    matrix_left: np.ndarray
    matrix_weight: np.ndarray
    matrix_target: np.ndarray


@dataclass(frozen=True, eq=False)
class BusSchur:
    """Symbolic coefficient slots for independent 1×1 and 2×2 bus pivots."""

    dense_limit = 128

    layers: tuple[_BusLayer, ...]
    coordinates: np.ndarray
    core_matrix: np.ndarray
    core_rhs: np.ndarray
    n: int

    @classmethod
    def from_pattern(cls, rows, columns, variable_buses):
        n = len(variable_buses)
        buses, bus_of = np.unique(variable_buses, return_inverse=True)
        variables = [[] for _ in buses]
        for i, bus in enumerate(bus_of):
            variables[bus].append(i)
        neighbors = [set() for _ in buses]
        for a, b in zip(bus_of[rows], bus_of[columns], strict=True):
            if a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)

        slots = {}
        def slot(i, j):
            return slots.setdefault((i, j), len(slots))

        original = np.asarray([slot(i, j) for i, j in zip(rows, columns, strict=True)], np.int32)
        for i in range(n):
            slot(i, n)
        remaining = set(range(len(buses)))
        count = n
        layers = []
        while count > cls.dense_limit:
            # A low-degree independent set bounds fill. Neighboring eliminated
            # buses can never read a Schur update from this same wave.
            degrees = [len(neighbors[b]) for b in remaining]
            cutoff = max(min(degrees) + 1, int(np.quantile(degrees, 0.35)))
            candidates = sorted((b for b in remaining if len(neighbors[b]) <= cutoff),
                                key=lambda b: (len(neighbors[b]), b))
            blocked = set()
            selected = []
            for b in candidates:
                if b not in blocked:
                    selected.append(b)
                    blocked.update(neighbors[b])
            boundaries = [[i for other in sorted(neighbors[b]) for i in variables[other]]
                          for b in selected]
            width = max(map(len, boundaries))
            count_buses = len(selected)
            diagonal = np.full((count_buses, 2, 2), -1, np.int32)
            right = np.full((count_buses, 2, width + 1), -1, np.int32)
            left = np.full((count_buses, width, 2), -1, np.int32)
            update = np.full((count_buses, width, width + 1), -1, np.int32)
            boundary = np.full((count_buses, width), n, np.int32)
            interior = np.full((count_buses, 2), n, np.int32)
            for h, (b, adjacent) in enumerate(zip(selected, boundaries, strict=True)):
                local = variables[b]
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
                for other in neighbors[b]:
                    neighbors[other].discard(b)
                    neighbors[other].update(neighbors[b] - {other})
                remaining.remove(b)
                count -= len(local)
            layers.append(_BusPattern(diagonal, right, left, update, boundary, interior))
        core = np.asarray([i for b in sorted(remaining) for i in variables[b]], np.int32)
        matrix = np.asarray([[slot(i, j) for j in core] for i in core], np.int32).reshape(len(core), len(core))
        core_rhs = np.asarray([slot(i, n) for i in core], np.int32)
        return cls._pack_layers(layers, original, core, matrix, core_rhs, len(slots), n)

    @classmethod
    def _pack_layers(cls, patterns, original, core, matrix, core_rhs, slots, n):
        # Keep only live entries of each successive Schur complement. Sort
        # contributions by destination for the sparse summation in each wave.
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
        for i, layer in enumerate(patterns):
            bus, row, col = np.nonzero(layer.update >= 0)
            dest = layer.update[bus, row, col]
            order = np.argsort(dest, kind="stable")
            bus, row, col, dest = (idx[order] for idx in (bus, row, col, dest))
            next_slots = np.flatnonzero(last_read[:slots] > i)
            targets = np.searchsorted(next_slots, dest).astype(np.int32)
            left = position[layer.left[bus, row]]
            weight = (bus * layer.right.shape[-1] + col).astype(np.int32)
            boundary, real = substitution.pop()
            layers.append(_BusLayer(
                position[layer.diagonal], position[layer.right], left, weight, targets,
                position[next_slots], boundary, real,
            ))
            position[:] = len(next_slots) + 1
            position[next_slots] = np.arange(len(next_slots))
            position[-2] = len(next_slots)
        return cls(tuple(layers), known[:n], position[matrix], position[core_rhs], n)

    def solve(self, coefficients, rhs):
        padding = jnp.array([1., 0.], rhs.dtype)
        storage = jnp.concatenate((coefficients, rhs, padding))
        affine_rows = []
        for layer in self.layers:
            weights = solve_bus_block(storage[layer.diagonal], storage[layer.right])
            first, second = weights[:, 0].reshape(-1), weights[:, 1].reshape(-1)
            delta = -(storage[layer.left[:, 0]] * first[layer.weight]
                      + storage[layer.left[:, 1]] * second[layer.weight])
            reduced = storage[layer.retained].at[layer.target].add(delta, indices_are_sorted=True)
            storage = jnp.concatenate((reduced, padding))
            affine_rows.append(weights)
        core = jnp.linalg.solve(storage[self.core_matrix], storage[self.core_rhs]) if self.core_rhs.size else rhs[:0]
        solution = jnp.concatenate((jnp.zeros(1, rhs.dtype), core))
        for layer, weights in zip(reversed(self.layers), reversed(affine_rows), strict=True):
            interior = weights[..., -1] - jnp.sum(weights[..., :-1] * solution[layer.boundary][:, None, :], axis=-1)
            solution = jnp.concatenate((solution, interior.reshape(-1)[layer.new_coordinates]))
        return solution[self.coordinates]

    def prepare_repeated_rhs(self, coefficient_count):
        """Bind coefficient-only elimination and substitutions for a new RHS.

        The KCL adjoint and its residual correction have the same matrix.
        Compact the RHS slots of the existing elimination plan so neither
        substitution repeats the numerical Schur-complement updates.
        """
        live_rhs = np.r_[np.full(coefficient_count, -1, np.int32),
                         np.arange(self.n, dtype=np.int32), np.int32(-1), np.int32(-1)]
        maps = []
        for layer in self.layers:
            width = layer.right.shape[-1]
            rhs_update = (layer.weight % width) == width - 1
            retained = live_rhs[layer.retained]
            is_rhs = retained >= 0
            new_rhs = np.full(len(retained) + 2, -1, np.int32)
            new_rhs[np.flatnonzero(is_rhs)] = np.arange(is_rhs.sum(), dtype=np.int32)
            pivot = live_rhs[layer.right[..., -1]]
            pivot = np.where(pivot >= 0, pivot, live_rhs.max() + 1)
            weights = layer.weight[~rhs_update]
            maps.append(_RhsLayer(
                pivot, retained[is_rhs], new_rhs[layer.target[rhs_update]],
                layer.weight[rhs_update] // width, layer.left[rhs_update], layer.left[~rhs_update],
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
                factors.append((diagonal, weights, storage[layout.rhs_left]))
                reduced = storage[layer.retained].at[layout.matrix_target].add(delta, indices_are_sorted=True)
                storage = jnp.concatenate((reduced, padding))
            if core_rhs.size:
                core_lu = jsl.lu_factor(storage[self.core_matrix])

            def solve_rhs(rhs):
                reduced = jnp.pad(rhs, (0, 1))
                interior_rhs = []
                for layout, (diagonal, _, left) in zip(maps, factors, strict=True):
                    local = solve_bus_block(diagonal, reduced[layout.pivot][..., None])[..., 0]
                    delta = -(left[:, 0] * local[layout.member, 0] + left[:, 1] * local[layout.member, 1])
                    next_rhs = reduced[layout.retained].at[layout.target].add(delta, indices_are_sorted=True)
                    reduced = jnp.pad(next_rhs, (0, 1))
                    interior_rhs.append(local)
                core = jsl.lu_solve(core_lu, reduced[core_rhs]) if core_rhs.size else rhs[:0]
                solution = jnp.pad(core, (1, 0))
                for layer, (_, weights, _), local in zip(
                    reversed(self.layers), reversed(factors), reversed(interior_rhs), strict=True,
                ):
                    interior = local - jnp.sum(weights * solution[layer.boundary][:, None, :], axis=-1)
                    solution = jnp.concatenate((solution, interior.reshape(-1)[layer.new_coordinates]))
                return solution[self.coordinates]
            return solve_rhs
        return factorize


def solve_bus_block(block, rhs):
    """Partial-pivot Gaussian elimination on one PV or PQ voltage block."""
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
