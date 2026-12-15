"""Direct KCL adjoints on independent domains coupled through a small separator."""

from collections.abc import Callable
from functools import partial
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from sageflex.networks.admittance_pivots import _ScalarFronts
from .bus_schur import BusSchur, augmented_entries, global_layout
from .elimination import EliminationPlan, PANEL
from sageflex.networks.separators import _junction_domains
from sageflex.networks.native_lu import apply_row_pivots, equation_widths


def _current_entries(rows, columns, n, phases):
    """Locate each transposed local-current entry in a real KCL matrix."""
    row_bus, column_bus = rows % n // phases, columns % n // phases
    row_phase = rows % phases + phases * (rows >= n)
    column_phase = columns % phases + phases * (columns >= n)
    return row_bus.astype(np.int32), column_phase.astype(np.int32), row_phase.astype(np.int32), row_bus == column_bus


def _coefficients(fixed, indices, current):
    buses, column, row, local = indices
    return fixed - jnp.where(local, current[buses, column, row], 0.)


def _row_sum(terms, rows, count):
    return jax.ops.segment_sum(terms, rows, count, indices_are_sorted=True)


class _Domain(NamedTuple):
    buses: np.ndarray
    nodes: np.ndarray
    indices: tuple
    plan: BusSchur
    attachment: np.ndarray
    boundary: np.ndarray
    fixed: np.ndarray
    incoming: np.ndarray
    feedback: np.ndarray
    equation_sums: Callable

    def tile_width(self, scenarios):
        """Return the number of domains solved together for each scenario.

        For (scenarios, width, nnz) double precision coefficients, aim for
        32 MiB per tile. Equal tiles share one loop body.
        """
        count = len(self.nodes)
        budget = max(1, min(count, (2**22) // (scenarios * self.fixed.shape[1])))
        return next(w for w in range(budget, 0, -1) if count % w == 0)


def _domain_coefficients(matrix, rows, columns):
    # Equal symbolic domains may have different physical admittances. Retain
    # one copy of a numerical block only when every one of its entries agrees.
    rows, columns = np.broadcast_arrays(rows, columns)
    if rows.size:
        entries = np.asarray(matrix[rows.ravel(), columns.ravel()]).reshape(rows.shape)
    else:
        entries = np.empty(rows.shape, dtype=matrix.dtype)
    if len(entries) > 1 and np.all(entries == entries[0]):
        return entries[:1].copy()
    return entries


def _member(coefficients, index):
    return coefficients[0] if len(coefficients) == 1 else jnp.asarray(coefficients)[index]


def _domain_equations(rows, columns, fixed, indices, count, phases):
    """Group the terms of the transposed current balance by bus.

    The (nnz,) row and column indices address n = count real equations.
    The fixed admittance has shape (d, nnz) for d domains, or (1, nnz)
    if all domains agree. Each local block has 2p columns for p phases.
    Only these columns depend on the operating point.
    """
    bus, column, row, local = indices
    width = 2 * phases
    derivative = (bus[local] * width + column[local]) * width + row[local]
    local_admittance = fixed[:, local].reshape(len(fixed), count, width)
    local_columns = columns[local].reshape(count, width)

    # Group rows of similar length. A missing neighbour has zero admittance.
    lengths = np.bincount(rows[~local], minlength=count)
    start = np.r_[np.int32(0), np.cumsum(lengths, dtype=np.int32)]
    widths = equation_widths(lengths)
    groups = [np.flatnonzero(widths == w) for w in np.unique(widths)]
    restore = np.argsort(np.concatenate(groups)).astype(np.int32)
    admittance = np.pad(fixed[:, ~local], ((0, 0), (0, 1)))
    neighbours = np.r_[columns[~local], np.int32(0)]
    couplings = []
    for equations in groups:
        offset = np.arange(lengths[equations].max(), dtype=np.int32)
        slots = np.where(offset < lengths[equations, None], start[equations, None] + offset, start[-1])
        couplings.append((admittance[:, slots], neighbours[slots]))

    def equation_sums(member, current, x):
        """Return signed and absolute sums (n,) for one domain.

        The current derivatives have shape (n/(2p), 2p, 2p). Multiply
        each entry of the transposed Jacobian by its adjoint from x (n,)
        before taking the absolute value for the error bound.
        """
        diagonal = _member(local_admittance, member) - current.ravel()[derivative].reshape(count, width)
        own = diagonal * x[local_columns]
        terms = [_member(y, member) * x[col] for y, col in couplings]
        external = jnp.concatenate([t.sum(axis=-1) for t in terms])[restore]
        magnitude = jnp.concatenate([jnp.abs(t).sum(axis=-1) for t in terms])[restore]
        return external + own.sum(axis=-1), magnitude + jnp.abs(own).sum(axis=-1)

    return equation_sums


def mapped(function, group, width):
    count = len(group.nodes)
    members = jnp.arange(count, dtype=jnp.int32)
    if width == count:
        return jax.vmap(function)(members)
    return jax.lax.map(function, members, batch_size=width)


class CoupledDomains(NamedTuple):
    """Independent matrix blocks with different incoming and outgoing contacts."""

    ports: np.ndarray
    core_y: np.ndarray
    port_current: tuple
    tiles: tuple

    def eliminate(self, system):
        """Eliminate interiors and their retained contacts into a common system."""
        current, rhs = system
        schur = _coefficients(self.core_y, self.port_current, current)
        reduced = rhs[self.ports]
        responses = []
        for group, width, layout in self.tiles:

            def response(member):
                blocks = current[jnp.asarray(group.buses)[member]]
                b = rhs[jnp.asarray(group.nodes)[member]]
                coefficients = _coefficients(_member(group.fixed, member), group.indices, blocks)
                (storage, _), weights = layout.reduce(augmented_entries(coefficients, b))
                matrix, load = storage[group.plan.core_matrix], storage[group.plan.core_rhs]
                retained = group.plan.coordinates[group.attachment] - 1
                incoming = _member(group.incoming, member)
                coupling = jnp.zeros((load.size, len(self.ports)), b.dtype).at[retained].set(incoming)
                response_rhs = jnp.concatenate((load[:, None], coupling), axis=1)
                return jnp.linalg.solve(matrix, response_rhs), weights
            solved, weights = mapped(response, group, width)
            feedback = group.plan.coordinates[group.boundary] - 1
            port_response = jnp.sum(group.feedback @ solved[:, feedback], axis=0)
            reduced = reduced - port_response[:, 0]
            schur = schur - port_response[:, 1:]
            responses.append((solved, weights))
        return (schur, reduced), responses

    def recover(self, junction_solution, responses):
        interior = []
        for (_, _, layout), (solved, weights) in zip(self.tiles, responses, strict=True):
            core = solved[..., 0] - solved[..., 1:] @ junction_solution
            def recover_one(x, local):
                return layout.recover(jnp.pad(x, (1, 0)), local)
            interior.append(jax.vmap(recover_one)(core, weights).ravel())
        return jnp.concatenate((junction_solution, *interior))


def solve_separator(system):
    matrix, load = system
    return jnp.linalg.solve(matrix, load)


def select_grouping(rows, columns, n, phases):
    """Use whole phase groups only when levels fall and both cost bounds hold."""
    paired = np.tile(np.arange(n, dtype=np.int32), 2)
    pairs = global_layout(rows, columns, paired)
    if phases == 1 or not pairs.layers:
        return pairs
    buses = global_layout(rows, columns, paired // phases, phases=phases)
    if (len(buses.layers) < len(pairs.layers)
            and buses.schur_products <= pairs.schur_products
            and sum(layer.right.size for layer in buses.layers)
            <= sum(layer.right.size for layer in pairs.layers)):
        return buses
    return pairs


def prepare_bordered_adjoint(admittance, fixed_transpose, pattern, phases):
    """Reuse the sparse symbolic layout while refactoring every operating point.

    The admittance has shape (n, n). The real KCL transpose and its
    pattern have shape (2n, 2n). For p phases per bus, the solver takes
    (n/p, 2p, 2p) current derivatives and a (2n,) voltage cotangent.
    It returns the (2n,) adjoint. Return None if the original network
    needs the general sparse LU path.

    Keep the conductors connected to a junction in the dense core of
    each domain. Only that core needs a right-hand side per junction
    coordinate. Recover the other conductors once the junction is known.
    """
    split = _junction_domains(admittance, 32, phases, symbolic=True)
    n = admittance.shape[0]
    junction, members_by_domain = (np.empty(0, np.int32), ()) if split is None else split
    ports = np.r_[junction, n + junction]
    full_pivots = _ScalarFronts.from_pattern(pattern)
    if full_pivots is None:
        return None
    all_rows = np.repeat(np.arange(2*n, dtype=np.int32), np.diff(pattern.indptr))
    all_columns = pattern.indices
    full_fixed = np.asarray(fixed_transpose[all_rows, all_columns]).ravel()
    full_current = _current_entries(all_rows, all_columns, n, phases)

    def pivoted(current, rhs):
        coefficients = _coefficients(full_fixed, full_current, current)
        return full_pivots.bind(coefficients)(rhs)

    # Count only copies after the first domain of each shape. Use the same
    # fraction as the fixed admittance solve. Below it, one right-hand side
    # avoids an extra solve for each junction coordinate.
    repeated = sum((len(group) - 1) * group.shape[1] for group in members_by_domain)
    largest = max((group.shape[1] for group in members_by_domain), default=0)
    # Keep each local contact in the dense core. The incoming and outgoing
    # contacts need not coincide for a nonsymmetric admittance matrix.
    contacts = []
    if len(ports) <= 16 and 4 * repeated >= n and 4 * largest <= 3 * n:
        for members in members_by_domain:
            inbound = np.unique(admittance[junction][:, members[0]].indices)
            outbound = np.unique(admittance[members[0]][:, junction].tocoo().row)
            retained = np.union1d(inbound, outbound)
            if 2 * len(retained) > PANEL:
                contacts.clear()
                break
            contacts.append((members, inbound, outbound, retained))

    whole_network = None if contacts else select_grouping(all_rows, all_columns, n, phases)

    # A padded row selects products from one KCL equation. The last
    # index selects zero, so short rows have the same sum and scale.
    row_index = None
    if whole_network is not None:
        lengths = np.diff(pattern.indptr)
        width = int(lengths.max())
        if len(lengths) * width <= 2**20:
            columns = np.arange(width, dtype=np.int32)
            row_index = np.where(columns < lengths[:, None], pattern.indptr[:-1, None] + columns, len(all_rows))

    core_y = fixed_transpose[ports][:, ports].toarray()
    port_current = _current_entries(ports[:, None], ports[None, :], n, phases)
    groups = []
    ordering = [ports]
    for members, inbound, outbound, retained in contacts:
        conductors = members.shape[1]
        physical = np.concatenate((members, n + members), axis=1)
        nodes = physical[0]
        ordering.append(physical.ravel())
        representative = members[0]
        edges = admittance[representative][:, representative].T.tocsr()
        edges.data = np.ones(edges.nnz, dtype=bool)
        # A real or imaginary coefficient can vanish in just one member.
        # Every complex edge has four possible entries in the real Jacobian.
        four_entries = sparse.bmat([[edges, edges], [edges, edges]], format="csr")
        local_pattern = pattern[nodes][:, nodes].astype(bool).maximum(four_entries).tocsr()
        local_pattern.sort_indices()
        rows = np.repeat(np.arange(len(nodes), dtype=np.int32), np.diff(local_pattern.indptr))
        cols = local_pattern.indices
        fixed = _domain_coefficients(fixed_transpose, physical[:, rows], physical[:, cols])
        indices = _current_entries(rows, cols, conductors, phases)
        local_plan = global_layout(rows, cols, np.tile(np.arange(conductors), 2), retained)
        attachment = np.r_[inbound, conductors + inbound]
        boundary = np.r_[outbound, conductors + outbound]
        incoming = _domain_coefficients(fixed_transpose, physical[:, attachment, None], ports[None, None, :])
        feedback = _domain_coefficients(fixed_transpose, ports[None, :, None], physical[:, None, boundary])
        groups.append(_Domain(members[:, ::phases] // phases, physical, indices,
                              local_plan, attachment, boundary, fixed, incoming, feedback,
                              _domain_equations(rows, cols, fixed, indices, len(nodes), phases)))
    restore = np.argsort(np.concatenate(ordering)).astype(np.int32)

    def direct(current, rhs, scenarios):
        if whole_network is not None:
            coefficients = _coefficients(full_fixed, full_current, current)
            return whole_network.layout(scenarios).solve(augmented_entries(coefficients, rhs))
        tiles = []
        for group in groups:
            width = group.tile_width(scenarios)
            tiles.append((group, width, group.plan.layout(scenarios * width)))
        level = CoupledDomains(ports, core_y, port_current, tuple(tiles))
        plan = EliminationPlan((level,), solve_separator, restore)
        return plan.solve((current, rhs))

    def equations(current, rhs, solution, scenarios):
        if whole_network is not None:
            terms = _coefficients(full_fixed, full_current, current) * solution[all_columns]
            if row_index is not None and scenarios * row_index.size <= 2**20:
                products = jnp.append(terms, 0.)[row_index]
                error = rhs - products.sum(axis=1)
                scale = jnp.abs(rhs) + jnp.abs(products).sum(axis=1)
            else:
                error = rhs - _row_sum(terms, all_rows, 2*n)
                scale = jnp.abs(rhs) + _row_sum(jnp.abs(terms), all_rows, 2*n)
            return error, jnp.all(jnp.isfinite(scale) & (jnp.abs(error) <= 1e-11 * scale))
        y = solution[ports]
        core = _coefficients(core_y, port_current, current)
        port_error = rhs[ports] - core @ y
        port_scale = jnp.abs(rhs[ports]) + jnp.abs(core) @ jnp.abs(y)
        errors, checks = [], []
        for group in groups:
            def residual(member):
                nodes = jnp.asarray(group.nodes)[member]
                blocks, b, x = current[jnp.asarray(group.buses)[member]], rhs[nodes], solution[nodes]
                incoming = _member(group.incoming, member)
                action, magnitude = group.equation_sums(member, blocks, x)
                action = action.at[group.attachment].add(incoming @ y)
                magnitude = magnitude.at[group.attachment].add(jnp.abs(incoming) @ jnp.abs(y))
                error, scale = b - action, jnp.abs(b) + magnitude
                return error, jnp.all(jnp.isfinite(scale) & (jnp.abs(error) <= 1e-11 * scale))
            error, accurate = mapped(residual, group, group.tile_width(scenarios))
            errors.append(error.ravel())
            checks.append(jnp.all(accurate))
            incident = solution[group.nodes[:, group.boundary]][..., None]
            port_error = port_error - jnp.sum(group.feedback @ incident, axis=0)[:, 0]
            port_scale = port_scale + jnp.sum(np.abs(group.feedback) @ jnp.abs(incident), axis=0)[:, 0]
        checks.append(jnp.all(jnp.isfinite(port_scale) & (jnp.abs(port_error) <= 1e-11 * port_scale)))
        return jnp.concatenate((port_error, *errors))[restore], jnp.all(jnp.stack(checks))

    def checked(current, rhs, scenarios):
        estimate = direct(current, rhs, scenarios)
        error, accurate = equations(current, rhs, estimate, scenarios)
        def recover(blocks, b, x, residual):
            improved = x + direct(blocks, residual, 1)
            _, ok = equations(blocks, b, improved, 1)
            return jax.lax.cond(ok, lambda: improved, lambda: pivoted(blocks, b))
        return apply_row_pivots(recover, (current, rhs, estimate, error), estimate, ~accurate)

    @jax.custom_batching.custom_vmap
    def solve(current, rhs):
        """Solve the transposed KCL equations at all operating points.

        For m buses and p phases, the current derivatives have shape
        (..., m, 2p, 2p). The load and solution have shape (..., 2mp).
        Count all mapped axes when choosing the number of domains per tile.
        """
        shape = np.broadcast_shapes(current.shape[:-3], rhs.shape[:-1])
        solve_batch = partial(checked, scenarios=prod(shape))
        # Build the inner map first. Keep a shared operand outside its map.
        for axis in reversed(range(len(shape))):
            shared_current = current.shape[axis] != shape[axis]
            shared_rhs = rhs.shape[axis] != shape[axis]
            if shared_current:
                current = current.squeeze(axis)
            if shared_rhs:
                rhs = rhs.squeeze(axis)
            axes = (None if shared_current else 0, None if shared_rhs else 0)
            solve_batch = jax.vmap(solve_batch, in_axes=axes)
        return solve_batch(current, rhs)

    @solve.def_vmap
    def batched(size, in_batched, current, rhs):
        """Mark an unmapped operand with a singleton axis until all batch axes are known."""
        if not in_batched[0]:
            current = current[None]
        if not in_batched[1]:
            rhs = rhs[None]
        return solve(current, rhs), True
    return solve
