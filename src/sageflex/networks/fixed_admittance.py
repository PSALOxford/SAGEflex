"""Reusable direct solves for the complex non-slack feeder admittance.

Independent conductor domains have diagonal block D and couplings B and C
to the separator. Elimination gives S = Y_ss - C D^-1 B. The stored blocks
reduce a right-hand side to [b_s - C D^-1 b_i, D^-1 b_i] and recover the
interior voltage as D^-1 b_i - D^-1 B v_s. Apply the transposed maps in
reverse order for the ordinary complex transpose used by JAX.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.experimental.sparse import BCSR
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from sageflex.networks.admittance_pivots import physical_pivots
from sageflex.networks.native_lu import SparseLU, _eliminate_columns, _pivot_panels, apply_row_pivots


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
    is_separator = np.zeros(graph.shape[0], dtype=bool)
    is_separator[separator] = True
    boundaries = []
    for nodes in domains:
        neighbors = graph[nodes].indices
        boundaries.append(np.unique(neighbors[is_separator[neighbors]]))
    return domains, separator, boundaries


class _DomainFactors(NamedTuple):
    nodes: np.ndarray
    boundary: np.ndarray
    inverse: jax.Array
    right: jax.Array
    left: jax.Array


def _block_matvec(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _stage_product(domains, coupled_domains):
    """Choose the contraction from the work across independent right-hand sides."""
    if coupled_domains > 32:
        return _block_matvec
    entries_per_rhs = sum(d.inverse.size + d.left.size + d.right.size for d in domains)

    @jax.custom_batching.custom_vmap
    def multiply(matrix, rhs):
        # Small reductions can fuse with the gathers. A shared-factor dot avoids
        # expanding every block over all right-hand sides at larger widths.
        if prod(rhs.shape[:-2]) * entries_per_rhs <= 3 * 2**19:
            return jnp.sum(matrix * rhs[..., None, :], axis=-1)
        return jnp.einsum("gij,...gj->...gi", matrix, rhs)

    @multiply.def_vmap
    def multiply_batch(_size, mapped, matrix, rhs):
        matrix_mapped, rhs_mapped = mapped
        if matrix_mapped:
            return jax.vmap(_block_matvec, in_axes=(0, 0 if rhs_mapped else None))(matrix, rhs), True
        # Recursion exposes all mapped RHS axes, including nested vmaps.
        return multiply(matrix, rhs), rhs_mapped

    def product(matrix, rhs):
        return multiply(matrix, rhs) if matrix.size <= 8192 else _block_matvec(matrix, rhs)

    return product


def _packed_positions(groups, dimension):
    order = np.concatenate([group.ravel() for group in groups])
    position = np.empty(dimension + 1, np.int32)
    position[order] = np.arange(order.size, dtype=np.int32)
    position[dimension] = order.size  # Zero padding follows all physical entries.
    return position


def _boundary_rows(domains, size):
    """Gather all domain contributions to each separator equation."""
    boundary = np.concatenate([domain.boundary.ravel() for domain in domains])
    present = np.flatnonzero(boundary < size)
    ordered = present[np.argsort(boundary[present], kind="stable")]
    lengths = np.bincount(boundary[present], minlength=size)
    starts = np.cumsum(lengths) - lengths
    ordered = np.append(ordered, len(boundary)).astype(np.int32)
    widths = np.asarray([1 << (max(1, int(n)) - 1).bit_length() for n in lengths])
    groups, equations = [], []
    for width in np.unique(widths):
        rows = np.flatnonzero(widths == width)
        column = np.arange(width)
        slots = np.where(column < lengths[rows, None], starts[rows, None] + column, len(present))
        groups.append(ordered[slots])
        equations.append(rows)
    restore = np.argsort(np.concatenate(equations)).astype(np.int32) if size else np.empty(0, np.int32)
    return tuple(groups), restore


class _AdmittanceStage(NamedTuple):
    separator: np.ndarray
    domains: tuple[_DomainFactors, ...]
    boundary_groups: tuple[np.ndarray, ...]
    boundary_order: np.ndarray
    voltage_slots: np.ndarray
    product: Callable[[jax.Array, jax.Array], jax.Array]

    def reduce(self, rhs, transpose):
        # Padded nodes and boundary entries refer to the trailing zero.
        padded = jnp.pad(rhs, (0, 1))
        boundary_rhs = rhs[self.separator]
        local, contributions = [], []
        for domain in self.domains:
            load = padded[domain.nodes]
            inverse = domain.inverse.swapaxes(-1, -2) if transpose else domain.inverse
            outgoing = domain.right.swapaxes(-1, -2) if transpose else domain.left
            local.append(self.product(inverse, load))
            contributions.append(self.product(outgoing, load).ravel())
        if self.boundary_groups:
            terms = jnp.pad(jnp.concatenate(contributions), (0, 1))
            sums = jnp.concatenate([jnp.sum(terms[rows], axis=1) for rows in self.boundary_groups])
            boundary_rhs = boundary_rhs - sums[self.boundary_order]
        return boundary_rhs, local

    def recover(self, boundary_voltage, local, transpose):
        voltage = [boundary_voltage]
        padded = jnp.pad(boundary_voltage, (0, 1))
        for domain, interior in zip(self.domains, local, strict=True):
            incoming = domain.left.swapaxes(-1, -2) if transpose else domain.right
            inside = interior - self.product(incoming, padded[domain.boundary])
            voltage.append(inside.ravel())
        return jnp.concatenate(voltage)[self.voltage_slots]


def _inverse_amplification(matrix, inverse):
    """Bound cancellation when applying an inverse and its ordinary transpose."""
    absolute, absolute_inverse = jnp.abs(matrix), jnp.abs(inverse)
    return jnp.maximum(jnp.max(absolute @ absolute_inverse, axis=(-2, -1)),
                       jnp.max(absolute_inverse @ absolute, axis=(-2, -1)))


@jax.jit
def _factor_domains(diagonal, right, left):
    """Build local inverse and transfer maps from a pivoted LU per domain."""
    factors = jsl.lu_factor(diagonal)
    identity = jnp.broadcast_to(jnp.eye(diagonal.shape[-1], dtype=diagonal.dtype), diagonal.shape)
    inverse = jsl.lu_solve(factors, identity)
    right_weights = jsl.lu_solve(factors, right)
    left_weights = jsl.lu_solve(factors, left.swapaxes(-2, -1), trans=1).swapaxes(-2, -1)
    amplification = _inverse_amplification(diagonal, inverse)
    amplification = jnp.maximum(amplification, jnp.max(jnp.abs(right_weights), axis=(-2, -1)))
    amplification = jnp.maximum(amplification, jnp.max(jnp.abs(left_weights), axis=(-2, -1)))
    stable = amplification < 1. / np.sqrt(np.finfo(np.float64).eps)
    return inverse, right_weights, left_weights, left @ right_weights, stable


def _factor_entries(coefficients, diagonal, right, left, panel_width):
    """Use fixed JAX panel shapes across domain groups and Schur levels."""
    count, width = diagonal.shape[:2]
    border = right.shape[2]
    border_tile = max(16, 1 << (border - 1).bit_length())
    tile = max(1, min(128, 262144 // (max(panel_width, border_tile) ** 2)))
    identity = np.eye(panel_width, dtype=coefficients.dtype)
    factors = []
    for start in range(0, count, tile):
        stop = min(start + tile, count)
        used = stop - start
        d = np.broadcast_to(identity, (tile, panel_width, panel_width)).copy()
        b = np.zeros((tile, panel_width, border_tile), coefficients.dtype)
        c = np.zeros((tile, border_tile, panel_width), coefficients.dtype)
        d[:used, :width, :width] = coefficients[diagonal[start:stop]]
        b[:used, :width, :border] = coefficients[right[start:stop]]
        c[:used, :border, :width] = coefficients[left[start:stop]]
        inverse, right_weights, left_weights, update, stable = jax.device_get(_factor_domains(d, b, c))
        factors.append((inverse[:used, :width, :width], right_weights[:used, :width, :border],
                        left_weights[:used, :border, :width], update[:used, :border, :border], stable[:used]))
    return tuple(np.concatenate(parts) for parts in zip(*factors, strict=True))


def _stage(pattern, values, domains, separator, boundaries):
    """Factor stable interior domains and assemble their Schur contributions."""
    n = pattern.shape[0]
    keys = _coordinates(pattern)
    padded = np.concatenate((np.asarray(values), np.array([0, 1], values.dtype)))
    panel_width = max(32, 1 << (max(map(len, domains)) - 1).bit_length())
    groups = {}
    for index, nodes in enumerate(domains):
        width = 1 << (len(nodes) - 1).bit_length()
        # A wide interface should only pad domains with comparable boundaries.
        border_width = 1 << (max(1, len(boundaries[index])) - 1).bit_length()
        groups.setdefault((width, border_width), []).append(index)

    # Share one multiplication across rare tile shapes. Common shapes and
    # wide interfaces keep their own sizes to bound the padded work.
    packed_groups = {}
    for (width, border_width), group in groups.items():
        if len(group) < 8:
            width, border_width = max(8, width), max(16, border_width)
        packed_groups.setdefault((width, border_width), []).extend(group)

    delayed = []
    factors = []
    corrections = []
    for (width, _), group in packed_groups.items():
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
        inverse, right, left, update, stable = _factor_entries(padded, d_slots, b_slots, c_slots, panel_width)
        stable = np.asarray(stable)
        delayed.extend(domains[i] for i in np.asarray(group)[~stable])
        keep = np.flatnonzero(stable)
        if keep.size:
            boundary = interface[keep]
            factors.append(_DomainFactors(interior[keep], boundary, jnp.asarray(inverse[keep]),
                                          jnp.asarray(right[keep]), jnp.asarray(left[keep])))
            block, row, col = np.nonzero((boundary < n)[:, :, None] & (boundary < n)[:, None, :])
            corrections.append((boundary[block, row], boundary[block, col], update[keep[block], row, col]))

    if not factors:
        return None
    if delayed:
        separator = np.sort(np.concatenate((separator, *delayed)))
    retained = len(separator)
    position = np.full(n + 1, retained, np.int32)
    position[separator] = np.arange(retained, dtype=np.int32)
    domains = tuple(f._replace(boundary=position[f.boundary]) for f in factors)
    rows, restore = _boundary_rows(domains, retained)
    voltage_slots = _packed_positions((separator, *(domain.nodes for domain in domains)), n)[:n]
    coupled_domains = sum(boundary.size > 0 for boundary in boundaries)
    stage = _AdmittanceStage(separator, domains, rows, restore, voltage_slots,
                             _stage_product(domains, coupled_domains))
    # Several domains can meet at the same separator entry.
    original = _coordinates(pattern[separator][:, separator].tocsr())
    original_slots = (_entry_slots(keys, separator[original // retained], separator[original % retained], n)
                      if retained else np.empty(0, np.int32))
    updates = [position[row].astype(np.int64) * retained + position[col] for row, col, _ in corrections]
    entries, destinations = np.unique(np.concatenate((original, *updates)), return_inverse=True)
    reduced = (sparse.csr_matrix((np.ones(len(entries), dtype=bool), (entries // retained, entries % retained)),
                                 shape=(retained, retained)) if retained else sparse.csr_matrix(np.empty((0, 0), bool)))

    @jax.jit
    def assemble(coefficients, slots, contributions, destinations):
        terms = jnp.concatenate((coefficients[slots], *(-c for c in contributions)))
        return jnp.zeros(len(entries), coefficients.dtype).at[destinations].add(terms)

    next_values = assemble(values, original_slots, tuple(c[2] for c in corrections), destinations)
    return stage, reduced, next_values


class _FixedFront(NamedTuple):
    factors: jax.Array
    weights: jax.Array
    rhs_rows: jax.Array
    rhs_offset: int
    voltage_offset: int
    boundary: np.ndarray


@partial(jax.jit, static_argnames=("pivots",), donate_argnums=(0,))
def _factor_front(storage, entries, rhs_rows, offset, pivots):
    # Only coefficients flow through the frontal tree during construction.
    front = storage[entries[..., :-1]]
    factors, _, permutation = jax.lax.linalg.lu(front[..., :pivots])
    right = jnp.take_along_axis(front[..., pivots:], permutation[..., None], axis=1)
    weights, contribution = _eliminate_columns(factors, right)
    if contribution.shape[1] and contribution.shape[2]:
        # A parent only reads the Schur contribution below the pivot rows.
        update = jnp.pad(contribution, ((0, 0), (pivots, 0), (0, 1)))
        storage = jax.lax.dynamic_update_slice_in_dim(storage, update.ravel(), offset, axis=0)
    return storage, factors, weights, jnp.take_along_axis(rhs_rows, permutation, axis=1)


def _factor_wide_core(pattern, values):
    """Factor the fixed sparse separator with partial row pivots, once for all RHS."""
    n = pattern.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(pattern.indptr))
    panels, workspace = _pivot_panels(rows, pattern.indices, np.arange(n, dtype=np.int32), pattern.indptr)
    nnz = len(rows)
    storage = jnp.zeros(workspace, values.dtype).at[:nnz].set(values).at[nnz + n + 1].set(1)
    # The last column of each symbolic front names RHS rows. Give child
    # contributions contiguous vector slots, separate from matrix storage.
    rhs_index = np.full(workspace, n, np.int32)
    rhs_index[nnz:nnz + n] = np.arange(n, dtype=np.int32)
    rhs_size = n + 1
    voltage_slots = _packed_positions((panel.variables for panel in panels), n)
    voltage_size = int(voltage_slots[n]) + 1
    voltage_offset = 0
    fronts = []
    for panel in panels:
        count, height, width = panel.entries.shape
        pivots = panel.variables.shape[1]
        storage, factors, weights, rhs_rows = _factor_front(
            storage, panel.entries, rhs_index[panel.entries[..., -1]], panel.offset, pivots)
        fronts.append(_FixedFront(factors, weights, rhs_rows, rhs_size, voltage_offset, voltage_slots[panel.boundary]))
        voltage_offset += panel.variables.size
        trailing = width - pivots
        rhs_slots = panel.offset + np.arange(1, count * height + 1).reshape(count, height) * trailing - 1
        remaining = rhs_slots[:, pivots:].ravel()
        rhs_index[remaining] = rhs_size + np.arange(len(remaining), dtype=np.int32)
        rhs_size += len(remaining)

    def substitute(rhs):
        work = jnp.pad(rhs, (0, rhs_size - n))
        local = []
        for front in fronts:
            pivot_rhs, residual = _eliminate_columns(front.factors, work[front.rhs_rows][..., None])
            local.append(pivot_rhs[..., 0])
            if residual.size:
                work = jax.lax.dynamic_update_slice_in_dim(work, residual.ravel(), front.rhs_offset, axis=0)
        voltage = jnp.zeros(voltage_size, rhs.dtype)
        for front, pivot_rhs in zip(reversed(fronts), reversed(local), strict=True):
            interior = pivot_rhs - (front.weights @ voltage[front.boundary][..., None])[..., 0]
            voltage = jax.lax.dynamic_update_slice_in_dim(voltage, interior.ravel(), front.voltage_offset, axis=0)
        return voltage[voltage_slots[:n]]

    transpose = jax.linear_transpose(substitute, jax.ShapeDtypeStruct((n,), values.dtype))
    return substitute, lambda rhs: transpose(rhs)[0]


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
    if symbolic and not len(junction) and matrix.shape[0] > 4 * domain_size:
        components, _ = csgraph.connected_components(graph, directed=False)
        if components > 1:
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
    """Find repeated domains that save fixed-admittance factor and solve work."""
    split = _junction_domains(matrix, domain_size)
    if split is None:
        return None
    junction, groups = split
    matched = [members for members in groups if len(members) > 1]
    saved = sum((len(m) - 1) * m.shape[1] for m in matched)
    if 4 * saved < matrix.shape[0]:
        return None
    unique = [members[0] for members in groups if len(members) == 1]
    return junction, np.concatenate((junction, *unique)), matched


def _factor_equal_components(matrix, junction, retained, groups, domain_size, core_size):
    """Solve the junctions from normalized group means, then each physical member."""
    representatives = np.concatenate((retained, *(members[0] for members in groups)))
    quotient = matrix[representatives][:, representatives].tocsr()
    quotient.sort_indices()
    sizes = [members.shape[1] for members in groups]
    multiplicity = np.repeat(np.asarray([1, *(len(m) for m in groups)]), [len(retained), *sizes])
    row = np.repeat(np.arange(quotient.shape[0]), np.diff(quotient.indptr))
    col = quotient.indices
    # A normalized group mean couples to the junctions with sqrt(m) on both sides.
    scale = np.where(row < len(junction), multiplicity[col], np.where(col < len(junction), multiplicity[row], 1))
    quotient.data = np.asarray(jnp.asarray(quotient.data) * jnp.sqrt(jnp.asarray(scale, dtype=jnp.float64)))
    common = _factor_partition(quotient, domain_size, core_size, prepare_recovery=False)[0]
    interiors = []
    for members in groups:
        nodes = members[0]
        local = matrix[nodes][:, nodes].tocsr()
        local.sort_indices()
        coupling = matrix[nodes][:, junction].tocsr(), matrix[junction][:, nodes].T.tocsr()
        # Each member uses its own physical equations once the junction
        # voltage is known. This avoids subtracting two large group averages.
        ports = []
        for port in coupling:
            active = np.flatnonzero(np.diff(port.indptr)).astype(np.int32)
            ports.append((active, jnp.asarray(port[active].toarray())))
        interiors.append((_factor_partition(local, domain_size, core_size, prepare_recovery=False)[0], ports))
    restore = np.argsort(np.concatenate((retained, *(m.ravel() for m in groups)))).astype(np.int32)

    def substitute(rhs, direction):
        means = [rhs[retained]]
        for members in groups:
            means.append(jnp.sum(rhs[members], axis=0) / np.sqrt(len(members)))
        average = common[direction](jnp.concatenate(means))
        boundary_voltage = average[:len(junction)]
        voltage = [average[:len(retained)]]
        for members, (factors, ports) in zip(groups, interiors, strict=True):
            rows, coefficients = ports[direction]
            forcing = jnp.zeros(members.shape[1], rhs.dtype).at[rows].set(coefficients @ boundary_voltage)
            voltage.append(jax.vmap(factors[direction])(rhs[members] - forcing).ravel())
        return jnp.concatenate(voltage)[restore]

    return lambda b: substitute(b, 0), lambda b: substitute(b, 1)


def factor_admittance(matrix, *, domain_size=32, core_size=96):
    """Prepare the fixed admittance and its ordinary transpose on the JAX device."""
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    operator = BCSR.from_scipy_sparse(matrix)
    repeated = _equal_components(matrix, domain_size) if matrix.shape[0] > 2 * core_size else None
    if repeated is None:
        direct, wide = _factor_partition(matrix, domain_size, core_size)
    else:
        direct = _factor_equal_components(matrix, *repeated, domain_size, core_size)
        transposed = matrix.T.tocsr()
        wide = physical_pivots(matrix, transposed)
        if wide is None:
            wide = _wide_pivot_core(matrix, jnp.asarray(matrix.data))
    if wide is not None:
        equations = (_backward_error(matrix), _backward_error(matrix.T.tocsr()))

    def checked(rhs, direction):
        x = direct[direction](rhs)
        if wide is None:
            return x
        full_pivot = wide[direction]
        certify, residual = equations[direction]
        def correct(b, estimate):
            refined = estimate + direct[direction](residual(b, estimate))
            return jax.lax.cond(certify(b, refined), lambda: refined, lambda: full_pivot(b))
        return apply_row_pivots(correct, (rhs, x), x, ~certify(rhs, x))

    return lambda rhs: jax.lax.custom_linear_solve(lambda x: operator @ x, rhs,
        solve=lambda _, b: checked(b, 0), transpose_solve=lambda _, b: checked(b, 1))


def _factor_partition(matrix, domain_size, core_size, *, prepare_recovery=True):
    pattern, values = matrix, jnp.asarray(matrix.data)
    stages = []
    wide_core = None
    while pattern.shape[0] > core_size:
        graph = _symmetric_graph(pattern)
        domains, separator, boundaries = _partition(graph, domain_size)
        elimination = _stage(pattern, values, domains, separator, boundaries)
        if elimination is None:
            if pattern.shape[0] > 2 * core_size:
                wide_core = _factor_wide_core(pattern, values)
            break
        stage, reduced, next_values = elimination
        stages.append(stage)
        pattern, values = reduced, next_values
    n = pattern.shape[0]
    core_inverse = None
    if n and wide_core is None:
        keys = _coordinates(pattern)
        core = jnp.zeros((n, n), values.dtype).at[keys // n, keys % n].set(values)
        factors = jsl.lu_factor(core)
        if stages and n <= core_size:
            # Apply a small, well-conditioned Schur block to all later RHS
            # in one product. Keep the pivoted solve for sensitive cores.
            inverse = jsl.lu_solve(factors, jnp.eye(n, dtype=values.dtype))
            if float(_inverse_amplification(core, inverse)) < 1 / np.sqrt(np.finfo(np.float64).eps):
                core_inverse = inverse

    def substitute(rhs, transpose):
        local = []
        for stage in stages:
            rhs, interior = stage.reduce(rhs, transpose)
            local.append(interior)
        if wide_core is not None:
            x = wide_core[int(transpose)](rhs)
        elif core_inverse is not None:
            x = (core_inverse.T if transpose else core_inverse) @ rhs
        else:
            x = jsl.lu_solve(factors, rhs, trans=int(transpose)) if n else rhs
        for stage, interior in zip(reversed(stages), reversed(local), strict=True):
            x = stage.recover(x, interior, transpose)
        return x

    direct = (lambda b: substitute(b, False), lambda b: substitute(b, True))
    wide = _wide_pivot_core(matrix, jnp.asarray(matrix.data)) if stages and prepare_recovery else None
    return direct, wide


def _backward_error(matrix):
    """Check every complex equation of the original matrix or its transpose."""
    lengths = np.diff(matrix.indptr)
    # Group short and long rows separately so a junction does not pad
    # its neighbors' residual and scaling sums.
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
        restore = np.argsort(np.concatenate([g[0] for g in groups])).astype(np.int32)
        def residual(rhs, voltage):
            terms = [rhs[rows] - jnp.sum(coefficients * voltage[columns], axis=1)
                     for rows, columns, coefficients, _ in groups]
            return jnp.concatenate(terms)[restore]
        return check, residual

    widths = np.asarray([1 << (max(1, int(n)) - 1).bit_length() for n in lengths])
    exact_rows, _ = group_checks(lengths)
    # A single gather checks short rows together when the padded layout
    # fits within three times the original sparse storage. Hubs keep separate tiles.
    max_width = int(lengths.max())
    if matrix.shape[0] * max_width <= 3 * matrix.nnz:
        widths = np.full_like(lengths, max_width)
    tiled_rows, residual = group_checks(widths)

    def certify(rhs, voltage):
        return jax.lax.platform_dependent(rhs, voltage, cpu=exact_rows, default=tiled_rows)
    return certify, residual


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
