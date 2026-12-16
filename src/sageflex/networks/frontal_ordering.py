"""Amalgamate dependent pivots before batching independent fronts."""

from collections import defaultdict

import numpy as np

from .elimination import BlockTree, DENSE_CEILING, PANEL, WORK_LIMIT


def frontal_blocks(coordinates, neighbors, levels, batch_size):
    """Group the bus pivots for a batch of Jacobians with the same pattern.

    Each of the m buses has a list of voltage coordinates, a list of
    surviving neighbors and an elimination level. Each output pair lists
    the variables to eliminate and the boundary that receives their update.
    """
    # The root factors B matrices at a cost proportional to B d³. Its d
    # pivot columns are sequential even when the arithmetic cost is small.
    max_pivots = PANEL
    work_limit = int(np.cbrt(256**3 / batch_size))
    dense_limit = min(DENSE_CEILING, max(max_pivots, work_limit))
    sizes = np.array([len(group) for group in coordinates])
    wave_size = np.bincount(levels, weights=sizes).astype(int)
    remaining = sizes.sum() - np.r_[0, np.cumsum(wave_size)[:-1]]
    stop = int(np.searchsorted(-remaining, -dense_limit))
    thin = np.flatnonzero(wave_size[:stop] < .12 * remaining[:stop])
    switch = int(thin[0]) if thin.size else stop
    children = [[] for _ in levels]
    depth = np.zeros_like(levels)
    groups = [list(bus) for bus in coordinates]
    root = []
    for bus, boundary in enumerate(neighbors):
        if levels[bus] >= stop:
            root.extend(coordinates[bus])
            groups[bus] = []
            continue
        if levels[bus] < switch:
            continue
        if boundary:
            children[boundary[0]].append(bus)
        if not children[bus]:
            continue

        # The parent can run one stage earlier only if all its last children fit.
        last = max(depth[child] for child in children[bus])
        siblings = [child for child in children[bus] if depth[child] == last]
        width = len(groups[bus]) + sum(len(groups[child]) for child in siblings)
        if width > max_pivots:
            depth[bus] = last + 1
            continue
        depth[bus] = last
        for child in siblings:
            groups[bus].extend(groups[child])
            groups[child] = []

    fronts = []
    for bus, pivots in enumerate(groups):
        if pivots:
            boundary = [v for i in neighbors[bus] for v in coordinates[i]]
            fronts.append((pivots, boundary))
    if root:
        fronts.append((root, []))
    return BlockTree([i for i, _ in fronts], [r for _, r in fronts])


def merge_front_groups(buckets, batch_size):
    """Combine independent fronts when the batch incurs little extra work.

    Input and output map (level, pivot count, boundary width) to front
    indices. The work estimate counts entries and products in a Schur update.
    """
    def work(pivots, width, count):
        size = pivots + width
        # Count assembly, LU factorization, triangular solves and the update.
        return count * (size * (size + 1) + pivots**3 / 3 + pivots * size * (width + 1))

    stages = defaultdict(list)
    for (level, pivots, width), fronts in sorted(buckets.items()):
        # Keep the explicit 2x2 kernel and the boundary-free root separate.
        stages[level, pivots == 2, width == 0].append((pivots, width, fronts))
    merged = {}
    for (level, _, _), groups in stages.items():
        while len(groups) > 1:
            pairs = []
            for i, (p, d, first) in enumerate(groups):
                for j in range(i + 1, len(groups)):
                    q, e, second = groups[j]
                    combined = work(max(p, q), max(d, e), len(first) + len(second))
                    extra = combined - work(p, d, len(first)) - work(q, e, len(second))
                    # Two panels of widths p and q need p + q pivot steps.
                    # In one batch they need max(p, q). Count saved pairs
                    # of steps in units of a two-coordinate bus pivot.
                    saved_steps = min(p, q) / 2
                    pairs.append((extra / saved_steps, i, j))
            work_per_step, i, j = min(pairs)
            if batch_size * work_per_step > WORK_LIMIT:
                break
            q, e, second = groups.pop(j)
            p, d, first = groups.pop(i)
            groups.append((max(p, q), max(d, e), first + second))
        for pivots, width, fronts in groups:
            merged.setdefault((level, pivots, width), []).extend(fronts)
    return merged
