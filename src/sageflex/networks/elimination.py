"""Block trees, their packed representations and the two Schur sweeps.

A level stores independent pivot sets I and their remaining neighbours R.
The first later block containing a member of R is the parent. A global
update can use R directly. Only fronts need explicit child transfers.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import NamedTuple

import numpy as np
from scipy import sparse

PANEL = 32
DENSE_CEILING = 128
THIN = 0.10
WORK_LIMIT = 2**20


class BlockTree(NamedTuple):
    """Ragged I and R lists in elimination order, in the current coordinate space.

    A greedy or BFS level is a forest with a shared, uneliminated separator.
    A frontal tree includes its roots. Each boundary uses the union of
    incoming and outgoing neighbours. The two sets of entries stay distinct.
    """

    interior: Sequence
    boundary: Sequence

    def dependencies(self, n):
        """Return owner[n], parent[m] and parallel level[m] for m closed fronts."""
        owner = np.empty(n, dtype=np.int32)
        for k, rows in enumerate(self.interior):
            owner[rows] = k
        parent = np.full(len(self.interior), -1, dtype=int)
        height = np.zeros_like(parent)
        for k, edge in enumerate(self.boundary):
            if len(edge):
                parent[k] = min(owner[edge])
                height[parent[k]] = max(height[parent[k]], height[k] + 1)
        return owner, parent, height


@dataclass(frozen=True, eq=False)
class EliminationPlan:
    """Static steps for one storage layout, a core solve and optional permutation.

    For fixed coefficients the state is a load. For varying coefficients
    it includes the current matrix entries. Each step returns the smaller
    system and the local responses needed to recover x_I = y - W x_R.
    The Python loops unroll at trace time. A child plan can stop at its
    core and let the shared separator solve supply the core solution.
    """

    levels: tuple
    solve_core: Callable
    restore: np.ndarray | None = None

    def reduce(self, system):
        """Return the reduced equations and one set of responses per level."""
        responses = []
        for level in self.levels:
            system, local = level.eliminate(system)
            responses.append(local)
        return system, responses

    def recover(self, x, responses):
        """Substitute in reverse level order and restore the original columns."""
        for level, local in zip(reversed(self.levels), reversed(responses), strict=True):
            x = level.recover(x, local)
        return x if self.restore is None else x[self.restore]

    def solve(self, system):
        """Solve a packed system and return the solution in input order."""
        core, responses = self.reduce(system)
        return self.recover(self.solve_core(core), responses)


class GreedyTree(NamedTuple):
    """Independent block levels and the remaining coordinates in original order."""

    levels: tuple[BlockTree, ...]
    core: np.ndarray
    next_batch: int | None
    sections: tuple | None


def independent_buses(remaining, neighbors):
    """Choose low-degree bus blocks that do not couple within this wave."""
    degrees = [len(neighbors[bus]) for bus in remaining]
    cutoff = max(min(degrees) + 1, int(np.quantile(degrees, 0.35)))
    candidates = sorted((bus for bus in remaining if len(neighbors[bus]) <= cutoff),
                        key=lambda bus: (len(neighbors[bus]), bus))
    selected = []
    blocked = set()
    for bus in candidates:
        if bus not in blocked:
            selected.append(bus)
            blocked.update(neighbors[bus])
    return selected


def eliminate_bus(bus, remaining, neighbors):
    """Connect the remaining neighbors that receive this bus's Schur update."""
    for other in neighbors[bus]:
        neighbors[other].discard(bus)
        neighbors[other].update(neighbors[bus] - {other})
    remaining.remove(bus)


def partition_core(remaining, neighbors, variables):
    """Split the final d equations along graph distance contours.

    The remaining bus indices, their neighbour sets and their voltage
    coordinates describe the reduced matrix. Return an (m, p) array of
    interior positions and (s,) boundary positions, or None for one LU.
    """
    buses = sorted(remaining)
    weight = np.array([len(variables[b]) for b in buses])
    d = weight.sum()
    connected = np.array([[i == j or i in neighbors[j] for i in buses] for j in buses])
    distance = sparse.csgraph.shortest_path(connected, directed=False, unweighted=True)
    radii = np.arange(1, int(distance[np.isfinite(distance)].max()))
    if not len(radii):
        return None

    # Each distance contour separates an outer region from every bus
    # with no direct connection to that region.
    outer = distance[:, None, :] > radii[None, :, None]
    inner = ~(outer @ connected)
    pairs = np.stack((inner, outer), axis=2)
    sizes = pairs @ weight
    valid = sizes.min(axis=2) > 0
    if not valid.any():
        return None

    # For three regions, keep just one inner and one outer candidate per
    # centre. Seek thirds. The middle cannot touch either end directly.
    loss = np.where(valid[:, :, None], abs(3 * sizes - d), 3 * d)
    centre = np.flatnonzero(valid.any(axis=1))
    radius = loss.argmin(axis=1)[centre]
    ends = np.unique(pairs[centre[:, None], radius, np.arange(2)].reshape(-1, len(buses)), axis=0)
    adjacent = ends @ connected
    i, j = np.nonzero(np.triu(~(ends @ adjacent.T), k=1))
    middle = ~(adjacent[i] | adjacent[j])
    triples = np.stack((ends[i], middle, ends[j]), axis=1)

    best = d**3 / 3 + d**2
    chosen = None
    for regions in (pairs[valid], triples[middle.any(axis=1)]):
        if not len(regions):
            continue
        m = regions.shape[1]
        widths = regions @ weight
        p = widths.max(axis=1)
        s = d - widths.sum(axis=1)
        # Count LU, triangular solves, Schur products and substitution.
        work = m * (p**3 / 3 + p**2 * (s + 1) + p * s * (s + 2)) + s**3 / 3 + s**2
        slots = m * (p + s) * (p + s + 1) + s * (s + 1)
        work[(slots >= d * (d + 1)) | (s == 0)] = np.inf
        k = work.argmin()
        if work[k] < best:
            best = work[k]
            chosen = np.repeat(regions[k], weight, axis=1)
    if chosen is None:
        return None
    width = max(chosen.sum(axis=1))
    positions = [np.pad(np.flatnonzero(row), (0, width - row.sum()), constant_values=-1) for row in chosen]
    return np.stack(positions), np.flatnonzero(~chosen.any(axis=0))


def greedy_tree(rows, columns, labels, retained=(), *, phases=1, batch_size=1, fronts=False):
    """Group n coordinates by label, then eliminate independent vertices.

    The two (nnz,) arrays keep the directed CSR order. Fill is undirected.
    For mixed one and two coordinate pivots, the same pass can also supply
    a frontal order. A dissection replaces the complete greedy order.
    """
    n = len(labels)
    buses, group = np.unique(labels, return_inverse=True)
    variables = [[] for _ in buses]
    for i, bus in enumerate(group):
        variables[bus].append(i)
    if phases > 1:
        variables = [np.reshape(v, (2, phases)).T.ravel().tolist() for v in variables]

    neighbors = [set() for _ in buses]
    for a, b in zip(group[rows], group[columns], strict=True):
        if a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)
    remaining = set(range(len(buses)))
    keep = set(np.searchsorted(buses, retained).tolist())
    order, levels = [], []
    count, updates = n, 0
    next_batch = None
    front_order = None
    thin_layer = False
    while n > PANEL and len(remaining) > len(keep):
        selected = independent_buses(remaining - keep, neighbors)
        removed = sum(len(variables[b]) for b in selected)
        thin = removed <= THIN * count
        if count <= DENSE_CEILING and thin:
            break
        if fronts and count > DENSE_CEILING:
            for b in selected:
                width = sum(len(variables[j]) for j in neighbors[b])
                updates += width * (width + 1)
            if thin and updates >= 8 * len(rows):
                front_order = dissection_order(rows, columns, group)
                if front_order is not None:
                    return None, (front_order, True)
                fronts = False
            thin_layer |= thin
            order.extend(selected)

        boundaries = [[i for other in sorted(neighbors[b]) for i in variables[other]]
                      for b in selected]
        if count <= PANEL:
            reduced = count - removed
            additions = sum(len(row) * (len(row) + 1) for row in boundaries)
            if additions >= count * (count + 1) - reduced * (reduced + 1):
                break
            threshold = WORK_LIMIT // (count**3 - reduced**3) + 1
            if batch_size < threshold:
                next_batch = threshold
                break
        levels.append(BlockTree([variables[b] for b in selected], boundaries))
        for b in selected:
            eliminate_bus(b, remaining, neighbors)
        count -= removed
        if fronts and count <= DENSE_CEILING:
            if thin_layer:
                front_order = complete_order(variables, order, remaining, neighbors)
            fronts = False

    core = np.asarray([i for b in sorted(remaining) for i in variables[b]], np.int32)
    sections = None
    if levels and PANEL < count <= DENSE_CEILING:
        sections = partition_core(remaining, neighbors, variables)
    return GreedyTree(tuple(levels), core, next_batch, sections), (front_order, False)


def complete_order(variables, order, remaining, neighbors):
    """Reuse all filled edges above the dense tail. Finish only the last vertices."""
    tail = sorted(remaining)
    permutation = order + tail
    rank = np.argsort(permutation)
    # Removing a vertex leaves its own neighbour set frozen at its pivot.
    later = [sorted(rank[j] for j in neighbors[i]) for i in order]
    residual = {i: neighbors[i].copy() for i in tail}
    active = remaining.copy()
    for i in tail:
        later.append(sorted(rank[j] for j in residual[i]))
        eliminate_bus(i, active, residual)
    levels = np.zeros(len(permutation), dtype=int)
    for k, boundary in enumerate(later):
        if boundary:
            parent = boundary[0]
            levels[parent] = max(levels[parent], levels[k] + 1)
    return [variables[i] for i in permutation], later, levels


def dissection_order(rows, columns, bus):
    """Dissect the original graph, including vertices already visited by greedy."""
    if find_spec("pymetis") is None:
        return None
    import pymetis

    n = int(bus.max()) + 1
    graph = sparse.csr_matrix((np.ones(len(rows), bool), (bus[rows], bus[columns])), shape=(n, n))
    graph = graph.maximum(graph.T)
    graph.setdiag(False)
    graph.eliminate_zeros()
    graph.sort_indices()
    adjacency = pymetis.CSRAdjacency(graph.indptr.astype(pymetis.zero_copy_dtype(), copy=False),
                                     graph.indices.astype(pymetis.zero_copy_dtype(), copy=False))
    # Each separator costs one coordinate per PV bus and two per PQ bus.
    options = pymetis.Options(nseps=4)
    order, inverse = map(np.asarray, pymetis.nested_dissection(
        adjacency, vweights=np.bincount(bus).tolist(), options=options,
    ))
    return _dependencies(graph, bus, order, inverse)


def _dependencies(graph, bus, order, inverse):
    """Find the later neighbours of each bus after symbolic elimination.

    The graph has shape (m, m). The bus array maps n voltage coordinates
    to bus indices. The (m,) permutation order maps elimination rank to
    bus index. Its inverse maps bus index to rank. Return the free
    coordinates, later neighbour ranks and level for each of the m ranks.
    """
    coordinates = [[] for _ in order]
    for variable, rank in enumerate(inverse[bus]):
        coordinates[rank].append(variable)
    reordered = graph[order][:, order].tocsr()
    upper = [set(int(j) for j in reordered.indices[a:b] if j > i)
             for i, (a, b) in enumerate(zip(reordered.indptr[:-1], reordered.indptr[1:], strict=True))]
    levels = np.zeros(len(order), dtype=int)
    neighbors = []
    for bus_rank, adjacent in enumerate(upper):
        higher = sorted(adjacent)
        neighbors.append(higher)
        if higher:
            parent = higher[0]
            upper[parent].update(higher[1:])
            levels[parent] = max(levels[parent], levels[bus_rank] + 1)
    return coordinates, neighbors, levels
