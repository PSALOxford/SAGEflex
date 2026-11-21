"""Full physical row pivoting for a fixed sparse admittance, using scalar fronts."""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse.linalg import splu


def _assemble_rows(matrix, permutation, pattern):
    """Map physical rows and child residual rows into scalar fronts."""
    n = matrix.shape[0]
    ptr, cols = pattern.indptr, pattern.indices
    width = np.diff(ptr).astype(np.int64)  # Pivot plus the boundary columns.
    parent = np.full(n + 1, n, np.int32)
    children = np.flatnonzero(width > 1)
    parent[children] = cols[ptr[children] + 1]
    owner = np.minimum.reduceat(permutation[matrix.indices], matrix.indptr[:-1])
    counts = np.bincount(owner, minlength=n)
    # A pivot consumes one row. Sum (original row count - 1) over its
    # subtree to obtain the number of residual rows passed to the parent.
    residual = counts - 1
    ancestor = parent[:n]
    while np.any(ancestor < n):
        carried = np.zeros(n + 1, np.int64)
        np.add.at(carried, ancestor, residual)
        residual = residual + carried[:n]
        ancestor = np.r_[ancestor, n][ancestor]
    height = residual + 1
    starts = np.r_[0, np.cumsum(height * (width + 1))]
    offsets = matrix.nnz + n + 1 + np.r_[0, np.cumsum(height * width)]
    dtype = np.int32 if max(starts[-1], offsets[-1]) < 2**31 else np.int64
    entries = np.full(starts[-1], matrix.nnz + n, dtype=dtype)
    keys = np.repeat(np.arange(n, dtype=np.int64) * n, width) + cols

    def locate(front, column):
        coordinate = front.astype(np.int64) * n + column
        slot = np.searchsorted(keys, coordinate)
        if not np.array_equal(keys[np.minimum(slot, len(keys) - 1)], coordinate):
            return None
        return slot - ptr[front]

    order = np.argsort(owner, kind="stable")
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n) - np.repeat(np.cumsum(counts) - counts, counts)
    base = starts[owner] + rank * (width[owner] + 1)
    entries[base + width[owner]] = matrix.nnz + np.arange(n)
    row = np.repeat(np.arange(n, dtype=np.int32), np.diff(matrix.indptr))
    # Limit temporary index arrays while constructing a large physical layout.
    chunk = 1 << 20
    for start in range(0, matrix.nnz, chunk):
        e = np.arange(start, min(start + chunk, matrix.nnz))
        slot = locate(owner[row[e]], permutation[matrix.indices[e]])
        if slot is None:
            return None
        entries[base[row[e]] + slot] = e

    children = children[np.argsort(parent[children], kind="stable")]
    totals = np.cumsum(residual[children]) - residual[children]
    first = np.searchsorted(parent[children], parent[children])
    target_row = np.zeros(n, np.int64)
    target_row[children] = counts[parent[children]] + totals - totals[first]
    ends = np.cumsum(residual * width)
    for start in range(0, int(ends[-1]), chunk):
        e = np.arange(start, min(start + chunk, ends[-1]))
        child = np.searchsorted(ends, e, side="right")
        local = e - (ends[child] - residual[child] * width[child])
        r, c = np.divmod(local, width[child])
        front = parent[child]
        target_col = width[front].copy()  # The last column carries the RHS.
        physical = c < width[child] - 1
        column = cols[ptr[child[physical]] + 1 + c[physical]]
        slot = locate(front[physical], column)
        if slot is None:
            return None
        target_col[physical] = slot
        dest = starts[front] + (target_row[child] + r) * (width[front] + 1) + target_col
        entries[dest] = offsets[child] + width[child] + local
    return entries, starts[:-1].astype(dtype), offsets[:-1].astype(dtype), height.astype(dtype), int(offsets[-1])


@dataclass
class _ScalarFronts:
    permutation: np.ndarray
    front_ptr: np.ndarray
    front_columns: np.ndarray
    entries: np.ndarray
    starts: np.ndarray
    offsets: np.ndarray
    heights: np.ndarray
    workspace: int

    @classmethod
    def from_pattern(cls, matrix):
        # Symbolic QR bounds the active columns under any choice of pivot row.
        # Its ordering uses a synthetic graph Laplacian with no Y coefficients.
        graph = matrix.astype(bool)
        normal = (graph.T @ graph).astype(np.float64).tocsr()
        normal.setdiag(0.)
        normal.eliminate_zeros()
        normal.data[:] = -1.
        normal.setdiag(1. + np.diff(normal.indptr))
        template = splu(normal.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                        options={"SymmetricMode": True})
        pattern = template.L
        pattern.sort_indices()
        permutation = template.perm_c.copy()
        layout = _assemble_rows(matrix, permutation, pattern)
        if layout is None:
            return None
        return cls(permutation, pattern.indptr, pattern.indices, *layout)

    def bind(self, values):
        n = len(self.permutation)
        widths = np.diff(self.front_ptr)
        h = jnp.arange(int(self.heights.max()))
        c = jnp.arange(int(widths.max()))
        ptr, columns, heights, widths, entries, starts, offsets = map(jnp.asarray, (
            self.front_ptr, self.front_columns, self.heights, widths, self.entries, self.starts, self.offsets))

        def visit_fronts(step, initial):
            # Preserve the exact pivot order. Short inner ranges bound compiler
            # analysis of dynamic slices in very long elimination trees.
            block = 64
            if n <= block:
                return jax.lax.fori_loop(0, n, step, initial)
            def visit_block(index, state):
                start = index * block
                return jax.lax.fori_loop(start, jnp.minimum(start + block, n), step, state)
            return jax.lax.fori_loop(0, (n + block - 1) // block, visit_block, initial)

        def solve(rhs):
            work = jnp.pad(jnp.concatenate((values, rhs)), (0, self.workspace - n - values.size))

            def eliminate(i, work):
                height, width = heights[i], widths[i]
                origin = starts[i] + h * (width + 1)
                left = work[entries[origin]]
                pivot = jnp.argmax(jnp.where(h < height, jnp.abs(left), -1.))
                right = work[entries[origin[:, None] + 1 + c[None, :]]]
                weights = right[pivot] / left[pivot]
                order = jnp.where(h == 0, pivot, jnp.where(h == pivot, 0, h))
                update = right[order] - left[order, None] * weights
                update = jnp.where(h[:, None] == 0, weights, update)
                dest = offsets[i] + h[:, None] * width + c
                valid = (h[:, None] < height) & (c < width)
                return work.at[jnp.where(valid, dest, self.workspace)].set(update, mode="drop")

            work = visit_fronts(eliminate, work)
            def recover(step, x):
                i = n - 1 - step
                width = widths[i]
                following = x[columns[ptr[i] + 1 + c]]
                coeff = work[offsets[i] + c]
                voltage = work[offsets[i] + width - 1] - jnp.sum(jnp.where(c < width - 1, coeff * following, 0.))
                return x.at[i].set(voltage)
            return visit_fronts(recover, jnp.zeros(n, rhs.dtype))[self.permutation]
        return solve


def physical_pivots(matrix, transposed):
    """Bind full row-pivot solves of Y and its ordinary transpose."""
    forward = _ScalarFronts.from_pattern(matrix)
    if forward is None:
        return None
    same = np.array_equal(matrix.indptr, transposed.indptr) and np.array_equal(matrix.indices, transposed.indices)
    reverse = forward if same else _ScalarFronts.from_pattern(transposed)
    if reverse is None:
        return None
    return forward.bind(jnp.asarray(matrix.data)), reverse.bind(jnp.asarray(transposed.data))
