"""Multifrontal Schur solves on an ordered transmission Jacobian."""

from collections import defaultdict
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from sageflex.networks.bus_schur import solve_boundary_columns, solve_bus_block
from .frontal_ordering import frontal_blocks, merge_front_groups
from .elimination import EliminationPlan, PANEL, WORK_LIMIT


@dataclass(frozen=True, eq=False)
class _Transfers:
    sources: tuple
    destinations: np.ndarray

    @classmethod
    def pack(cls, by_group):
        sources = tuple((group, np.concatenate([src for src, _ in pairs]).astype(np.int32))
                        for group, pairs in by_group.items())
        destinations = [dst for pairs in by_group.values() for _, dst in pairs]
        return cls(sources, np.concatenate(destinations).astype(np.int32)
                   if destinations else np.empty(0, np.int32))

    def gather(self, blocks):
        return jnp.concatenate([blocks[group].ravel()[slots] for group, slots in self.sources])


@dataclass(frozen=True, eq=False)
class _FrontGroup:
    pivots: int
    boundary: int
    entries: np.ndarray
    from_children: _Transfers
    boundary_slots: np.ndarray
    assembly: tuple[np.ndarray, np.ndarray, np.ndarray] | None

    def eliminate(self, system):
        """Assemble coefficients and child contributions, then send F - C W upwards."""
        source, updates = system
        p = self.pivots
        children = self.from_children
        if self.assembly is None:
            front = source[self.entries]
            if children.sources:
                front = front.ravel().at[children.destinations].add(children.gather(updates)).reshape(front.shape)
            diagonal, right = front[:, :p, :p], front[:, :p, p:]
            left, boundary = front[:, p:, :p], front[:, p:, p:]
        else:
            physical, repeated, targets = self.assembly
            contributions = children.gather(updates)
            packed = jnp.concatenate((source[physical], contributions))
            if len(repeated):
                packed = packed.at[targets].add(contributions[repeated])
            # Read each block at the shape needed for the solve or Schur update.
            slots = self.entries
            diagonal, right = packed[slots[:, :p, :p]], packed[slots[:, :p, p:]]
            left, boundary = packed[slots[:, p:, :p]], packed[slots[:, p:, p:]]
        if p == 2:
            weight = solve_bus_block(diagonal, right)
        elif self.boundary:
            weight = solve_boundary_columns(diagonal, right)
        else:
            weight = jnp.linalg.solve(diagonal, right)
        update = None
        if self.boundary:
            product = (left[:, :, :1] * weight[:, :1, :] + left[:, :, 1:] * weight[:, 1:, :]
                       if p == 2 else left @ weight)
            update = boundary - product
        updates.append(update)

        return system, weight

    def recover(self, solution, weight):
        """Recover x_I from the already solved ancestor columns."""
        interior = weight[:, :, -1]
        if self.boundary:
            boundary = solution[self.boundary_slots]
            interior = interior - jnp.sum(weight[:, :, :-1] * boundary[:, None, :], axis=-1)
        return jnp.concatenate((solution, interior.ravel()))


def _frontal_assembly(entries, targets, zero, batch_size):
    """Choose how to assemble a group of n fronts with width w.

    The index array entries (n, w, w + 1) selects the Jacobian entries
    and right-hand side. The scalar zero indexes the first of two constants,
    0 and 1. Each child update adds to a flat index in targets (m,).
    All batch_size systems share one map of the same shape as entries.
    For compact assembly, also return the source indices (s,) and the
    child and destination indices (r,) for the r remaining additions.
    """
    # Use the front grouping budget to amortise the extra gather.
    minimum = WORK_LIMIT
    if not len(targets) or batch_size * entries.size < minimum:
        return entries, None
    flat = entries.ravel()
    physical = np.flatnonzero(flat < zero)
    source = np.r_[zero, zero + 1, flat[physical]].astype(np.int32)

    # The lowest source index selects the physical coefficient or the
    # first child term at a fill position. Only the other terms need sums.
    end = len(source) + len(targets)
    lookup = np.full(flat.shape, end, np.int32)
    lookup[flat == zero + 1] = 1
    lookup[physical] = np.arange(2, len(source))
    children = np.arange(len(source), end, dtype=np.int32)
    np.minimum.at(lookup, targets, children)
    lookup[lookup == end] = 0
    repeated = np.flatnonzero(lookup[targets] != children).astype(np.int32)
    saved = entries.size - len(source) - len(repeated)
    if batch_size * saved < minimum:
        return entries, None
    return lookup.reshape(entries.shape), (source, repeated, lookup[targets[repeated]])


def _prefer_fronts(bus_plan, fronts, buckets, batch_size):
    """Compare the two layouts before constructing the transfer indices.

    The bus plan and the list of (pivot, boundary) pairs cover the same n
    coordinates. Each bucket groups fronts at one level by their padded
    widths. Use the groups only if the saved panels pay for the extra work
    across the batch. A panel holds at most dense_limit pivot columns.
    """
    panel = PANEL
    d = bus_plan.core_rhs.size
    bus_depth = len(bus_plan.layers) + (d + panel - 1) // panel
    front_depth = sum((p + panel - 1) // panel for _, p, _ in buckets)
    saved = bus_depth - front_depth
    if saved <= 0:
        return False

    # Count assembly, LU, boundary solves, Schur updates and substitution.
    # The parent receives a square update and one load column from each child.
    front_work = sum(len(border) * (len(border) + 1) for _, border in fronts)
    for (_, p, w), members in buckets.items():
        size = p + w
        front_work += len(members) * (size * (size + 1) + p**3 / 3 + p * size * (w + 1) + p * w)

    # The bus layout reads the left coupling and multiplies it once per
    # target. It occasionally copies the entries that remain in use.
    bus_work = d * (d + 1) + d**3 / 3 + d**2
    for layer in bus_plan.layers:
        n, p, width = layer.right.shape
        bus_work += layer.diagonal.size + layer.right.size + (2 * p + 1) * layer.target.size
        bus_work += n * (p**3 / 3 + p**2 * width + p * (width - 1))
        if layer.retained is not None:
            bus_work += layer.retained.size
    return batch_size * (front_work - bus_work) <= WORK_LIMIT * saved


@dataclass(frozen=True, eq=False)
class FrontalSchur:
    """Store just the original entries and child contributions used by each front."""

    groups: tuple[_FrontGroup, ...]
    solution_order: np.ndarray

    @classmethod
    def from_tree(cls, rows, columns, dimension, tree, batch_size, bus_plan):
        """Construct the front indices only if they replace the bus layout.

        rows and columns index nnz original entries. The tree covers all
        dimension coordinates. For nested dissection bus_plan is None.
        """
        blocks = frontal_blocks(*tree, batch_size)
        owner, parent, height = blocks.dependencies(dimension)
        fronts = list(zip(*blocks, strict=True))
        buckets = defaultdict(list)
        for index, (pivots, boundary) in enumerate(fronts):
            # A PV bus shares the 2x2 PQ solve. Use the actual dimension at a root.
            size = len(pivots)
            panel = max(2, 1 << (size - 1).bit_length()) if boundary else size
            width = len(boundary)
            width = 8 * ((width + 7) // 8) if width > 4 else width
            buckets[height[index], panel, width].append(index)
        buckets = merge_front_groups(buckets, batch_size)

        if bus_plan is not None and not _prefer_fronts(bus_plan, fronts, buckets, batch_size):
            return None

        # Assign each physical entry to the first front that eliminates either endpoint.
        original = [dict() for _ in fronts]
        for slot, (index, row, col) in enumerate(zip(np.minimum(owner[rows], owner[columns]),
                                                      rows, columns, strict=True)):
            original[index][row, col] = slot
        for row in range(dimension):
            original[owner[row]][row, dimension] = len(rows) + row

        zero = len(rows) + dimension
        layouts = []
        address = {}
        solution_order = np.empty(dimension, dtype=np.int32)
        # Back substitution appends blocks in reverse elimination order.
        # Slot zero supplies the zero correction for padded boundary entries.
        offset = 1 + sum(p * len(members) for (_, p, _), members in buckets.items())
        for group, ((_, panel, width), indices) in enumerate(sorted(buckets.items())):
            offset -= len(indices) * panel
            size = panel + width
            entries = np.full((len(indices), size, size + 1), zero, dtype=np.int32)
            for member, index in enumerate(indices):
                pivots, boundary = fronts[index]
                positions = dict(zip(pivots, range(len(pivots)), strict=True))
                positions.update(zip(boundary, range(panel, panel + len(boundary)), strict=True))
                for (row, col), slot in original[index].items():
                    entries[member, positions[row], size if col == dimension else positions[col]] = slot
                padding = np.arange(len(pivots), panel)
                entries[member, padding, padding] = zero + 1
                address[index] = (group, member, positions)
                solution_order[pivots] = offset + member * panel + np.arange(len(pivots))
            layouts.append((panel, width, entries))

        # Send each update to the parent. Index all known boundary voltages directly.
        upward = [defaultdict(list) for _ in layouts]
        boundary_slots = [np.zeros((len(entries), width), np.int32) for _, width, entries in layouts]
        for index, (_, boundary) in enumerate(fronts):
            if not boundary:
                continue
            child, member, _ = address[index]
            target, target_member, positions = address[parent[index]]
            child_width = layouts[child][1]
            target_size = layouts[target][2].shape[1]
            source_rows = np.arange(len(boundary), dtype=np.int32)
            target_rows = np.asarray([positions[v] for v in boundary], dtype=np.int32)
            source_slots = ((member * child_width + source_rows[:, None]) * (child_width + 1)
                            + np.r_[source_rows, child_width])
            target_slots = ((target_member * target_size + target_rows[:, None]) * (target_size + 1)
                            + np.r_[target_rows, target_size])
            upward[target][child].append((source_slots.ravel(), target_slots.ravel()))
            boundary_slots[child][member, :len(boundary)] = solution_order[boundary]
        groups = []
        for (p, width, entries), up, slots in zip(layouts, upward, boundary_slots, strict=True):
            children = _Transfers.pack(up)
            lookup, assembly = _frontal_assembly(entries, children.destinations, zero, batch_size)
            groups.append(_FrontGroup(p, width, lookup, children, slots, assembly))
        return cls(tuple(groups), solution_order)

    def solve(self, coefficients, rhs):
        """Root fronts solve their last columns. Slot zero supplies padding."""
        source = jnp.concatenate((coefficients, rhs, jnp.array([0., 1.], dtype=rhs.dtype)))
        plan = EliminationPlan(self.groups, _empty_root, self.solution_order)
        return plan.solve((source, []))


def _empty_root(system):
    source, _ = system
    return jnp.zeros(1, source.dtype)
