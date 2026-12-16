"""Breadth-first cuts and repeated blocks of a directed sparse matrix."""

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .elimination import BlockTree


def _breadth_levels(graph):
    first = csgraph.dijkstra(graph, directed=False, indices=[0], unweighted=True)[0]
    return csgraph.dijkstra(graph, directed=False, indices=[int(first.argmax())], unweighted=True)[0].astype(np.int32)


def _separate_conductors(graph, domain_size):
    """Separate the conductor graph at junctions or breadth-first levels."""
    domains = []
    separators = []

    def visit(nodes, subgraph):
        if len(nodes) <= domain_size:
            domains.append(nodes)
            return
        def visit_subset(indices):
            if len(indices) <= domain_size:
                domains.append(nodes[indices])
            else:
                visit(nodes[indices], subgraph[indices][:, indices])

        count, labels = csgraph.connected_components(subgraph, directed=False)
        if count > 1:
            order = np.argsort(labels, kind="stable")
            for component in np.split(order, np.cumsum(np.bincount(labels))[:-1]):
                visit_subset(component)
            return
        # High-degree junctions can separate large, electrically distinct circuits.
        # Keep them only when removing them actually disconnects this component.
        lengths = np.diff(subgraph.indptr)
        if lengths.max() > domain_size:
            degree = lengths - (subgraph.diagonal() != 0)
            hubs = np.flatnonzero(degree > domain_size)
            if 0 < hubs.size <= domain_size:
                interior = np.flatnonzero(degree <= domain_size)
                interior_graph = subgraph[interior][:, interior]
                count, labels = csgraph.connected_components(interior_graph, directed=False)
                if count > 1:
                    separators.append(nodes[hubs])
                    order = np.argsort(labels, kind="stable")
                    for component in np.split(order, np.cumsum(np.bincount(labels))[:-1]):
                        visit_subset(interior[component])
                    return
        depth = _breadth_levels(subgraph)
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
        visit_subset(np.flatnonzero(depth < cut))
        visit_subset(np.flatnonzero(depth > cut))

    visit(np.arange(graph.shape[0], dtype=np.int32), graph)
    separator = np.sort(np.concatenate(separators)) if separators else np.empty(0, dtype=np.int32)
    return domains, separator


def _symmetric_graph(matrix):
    graph = matrix.copy()
    graph.data = np.ones(matrix.nnz, dtype=bool)
    return graph.maximum(graph.T).tocsr()


def _partition(graph, domain_size):
    domains, separator = _separate_conductors(graph, domain_size)
    is_separator = np.zeros(graph.shape[0], dtype=bool)
    is_separator[separator] = True
    boundaries = []
    for nodes in domains:
        neighbors = graph[nodes].indices
        boundaries.append(np.unique(neighbors[is_separator[neighbors]]))
    return BlockTree(domains, boundaries), separator


def _junction_domains(matrix, domain_size, phases=1, *, symbolic=False):
    """Group physical domains by directed D, B and C, keeping load blocks intact."""
    graph = _symmetric_graph(matrix)
    degree = np.diff(graph.indptr) - (graph.diagonal() != 0)
    junction = np.flatnonzero(degree > domain_size).astype(np.int32)
    if phases > 1:
        block = np.arange(matrix.shape[0], dtype=np.int32).reshape(-1, phases)
        same_bus = sparse.csr_matrix((np.ones(block.size * phases, bool),
            (np.repeat(block, phases, axis=1).ravel(), np.tile(block, (1, phases)).ravel())), shape=graph.shape)
        graph = graph.maximum(same_bus)
    if not len(junction) and matrix.shape[0] > 4 * domain_size:
        # Several identical subgraphs can meet at buses with fewer than
        # domain_size neighbours. Test the highest degree buses as a cut.
        peaks = np.flatnonzero(degree == degree.max()).astype(np.int32)
        components, _ = csgraph.connected_components(graph, directed=False)
        if len(peaks) <= domain_size:
            junction = peaks
        elif components > 1:
            junction = np.asarray([degree.argmax()], np.int32)
        else:
            # A narrow BFS level is also a separator in a low-degree network.
            depth = _breadth_levels(graph)
            width = np.bincount(depth)
            left, right = np.cumsum(width) - width, matrix.shape[0] - np.cumsum(width)
            balanced = np.flatnonzero(np.minimum(left, right) >= matrix.shape[0] // 4)
            if balanced.size:
                level = balanced[np.argmin(width[balanced] / np.sqrt(left[balanced] * right[balanced]))]
                junction = np.flatnonzero(depth == level).astype(np.int32)
    if phases > 1:
        junction = (np.unique(junction // phases)[:, None] * phases + np.arange(phases)).ravel().astype(np.int32)
    if not 0 < len(junction) <= domain_size:
        return None
    interior = np.flatnonzero(~np.isin(np.arange(matrix.shape[0]), junction)).astype(np.int32)
    count, labels = csgraph.connected_components(graph[interior][:, interior], directed=False)
    if count < 2:
        return None
    order = np.argsort(labels, kind="stable")
    packed = interior[order]
    sizes = np.bincount(labels)
    if not symbolic and len(np.unique(sizes)) == count:
        return None
    starts = np.r_[0, np.cumsum(sizes)]
    local = np.empty(matrix.shape[0], np.int32)
    local[packed] = np.arange(len(packed), dtype=np.int32) - np.repeat(starts[:-1], sizes)
    local[junction] = -1 - np.arange(len(junction), dtype=np.int32)

    def signatures(block, only_junction):
        rows = np.repeat(np.arange(len(packed), dtype=np.int32), np.diff(block.indptr))
        columns = local[block.indices]
        entries = np.flatnonzero(columns < 0) if only_junction else np.arange(len(rows))
        order = entries[np.lexsort((columns[entries], rows[entries]))]
        lengths = np.bincount(rows[order], minlength=len(packed)).astype(np.int32)
        offsets = np.r_[0, np.cumsum(lengths)][starts]
        columns = columns[order]
        coefficients = block.data[order] if not symbolic else None
        for i in range(count):
            ports = slice(offsets[i], offsets[i + 1])
            yield (lengths[starts[i]:starts[i+1]].tobytes(), columns[ports].tobytes(),
                   b"" if coefficients is None else coefficients[ports].tobytes())

    # The signatures cover D, B and C. Dictionary equality compares all bytes,
    # including both directed couplings and the row boundaries.
    groups = {}
    outgoing = signatures(matrix[packed], False)
    incoming = signatures(matrix.T.tocsr()[packed], True)
    for i, signature in enumerate(zip(outgoing, incoming, strict=True)):
        groups.setdefault(signature, []).append(packed[starts[i]:starts[i+1]])
    return junction, tuple(np.stack(members) for members in groups.values())


def _equal_components(matrix, domain_size):
    """Find equal domains in an (n, n) admittance with a domain size limit.

    Return junction indices (j,), retained indices (k,) and conductor indices
    (copies, width) per repeated domain, or None for ordinary partitioning.
    """
    split = _junction_domains(matrix, domain_size)
    if split is None:
        return None
    junction, groups = split
    matched = [members for members in groups if len(members) > 1]
    # Isolated conductors, such as missing phases, save no junction work.
    connected = np.zeros(matrix.shape[0], bool)
    connected[matrix[junction].indices] = True
    connected[matrix[:, junction].nonzero()[0]] = True
    saved = sum((len(m) - 1) * m.shape[1] for m in matched if connected[m[0]].any())
    if 4 * saved < matrix.shape[0]:
        return None
    unique = [members[0] for members in groups if len(members) == 1]
    return junction, np.concatenate((junction, *unique)), matched
