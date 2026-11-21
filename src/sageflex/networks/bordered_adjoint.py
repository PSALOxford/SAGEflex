"""Direct KCL adjoints on independent domains coupled through a small separator."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from sageflex.networks.admittance_pivots import _ScalarFronts
from sageflex.networks.bus_schur import BusSchur
from sageflex.networks.fixed_admittance import _junction_domains
from sageflex.networks.native_lu import apply_row_pivots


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
    rows: np.ndarray
    columns: np.ndarray
    factor: Callable
    attachment: np.ndarray
    boundary: np.ndarray
    fixed: np.ndarray
    incoming: np.ndarray
    feedback: np.ndarray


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


def prepare_bordered_adjoint(admittance, fixed_transpose, pattern, phases):
    """Reuse the sparse symbolic layout while refactoring every operating point.

    For interior D, solve D [z W] = [b B] once. The port equation is
    (E - sum(C W)) y = d - sum(C z), and each interior is z - W y.
    """
    split = _junction_domains(admittance, 32, phases, symbolic=True)
    if split is None:
        return None
    junction, members_by_domain = split
    n = admittance.shape[0]
    ports = np.r_[junction, n + junction]
    # A wide border requires a dense response per port and conductor.
    if len(ports) > 16 or 4 * max(m.shape[1] for m in members_by_domain) > 3 * n:
        return None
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

    core_y = fixed_transpose[ports][:, ports].toarray()
    port_current = _current_entries(ports[:, None], ports[None, :], n, phases)
    groups = []
    ordering = [ports]
    for members in members_by_domain:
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
        local_plan = BusSchur.from_pattern(rows, cols, np.tile(np.arange(conductors), 2))
        factor = local_plan.prepare_repeated_rhs(len(cols))
        inbound = np.unique(admittance[junction][:, representative].indices)
        outbound = np.unique(admittance[representative][:, junction].tocoo().row)
        attachment = np.r_[inbound, conductors + inbound]
        boundary = np.r_[outbound, conductors + outbound]
        incoming = _domain_coefficients(fixed_transpose, physical[:, attachment, None], ports[None, None, :])
        feedback = _domain_coefficients(fixed_transpose, ports[None, :, None], physical[:, None, boundary])
        groups.append(_Domain(members[:, ::phases] // phases, physical, indices, rows, cols,
                              factor, attachment, boundary, fixed, incoming, feedback))
    restore = np.argsort(np.concatenate(ordering)).astype(np.int32)

    def mapped(function, group, scenarios):
        # Tile the domain axis. All scenarios see their own numeric Jacobian
        # within one device program. A small batch can work on more domains.
        count = len(group.nodes)
        members = jnp.arange(count, dtype=jnp.int32)
        budget = max(1, min(count, (2**22) // (scenarios * len(group.columns))))
        # Aim for 32 MiB of source coefficients per tile. Equal tiles share one loop body.
        width = next(w for w in range(budget, 0, -1) if count % w == 0)
        if width == count:
            return jax.vmap(function)(members)
        return jax.lax.map(function, members, batch_size=width)

    def direct(current, rhs, scenarios):
        schur = _coefficients(core_y, port_current, current)
        reduced = rhs[ports]
        responses = []
        for group in groups:
            def response(member):
                blocks = current[jnp.asarray(group.buses)[member]]
                b = rhs[jnp.asarray(group.nodes)[member]]
                coefficients = _coefficients(_member(group.fixed, member), group.indices, blocks)
                substitute = group.factor(coefficients)
                incoming = _member(group.incoming, member)
                coupling = jnp.zeros((b.size, len(ports)), b.dtype).at[group.attachment].set(incoming)
                right = jnp.concatenate((b[:, None], coupling), axis=1)
                return jax.vmap(substitute, in_axes=1, out_axes=1)(right)
            solved = mapped(response, group, scenarios)
            port_response = jnp.sum(group.feedback @ solved[:, group.boundary], axis=0)
            reduced = reduced - port_response[:, 0]
            schur = schur - port_response[:, 1:]
            responses.append(solved)
        junction_solution = jnp.linalg.solve(schur, reduced)
        interior = [(s[..., 0] - (s[..., 1:] @ junction_solution)).ravel() for s in responses]
        return jnp.concatenate((junction_solution, *interior))[restore]

    def equations(current, rhs, solution, scenarios):
        y = solution[ports]
        core = _coefficients(core_y, port_current, current)
        port_error = rhs[ports] - core @ y
        port_scale = jnp.abs(rhs[ports]) + jnp.abs(core) @ jnp.abs(y)
        errors, checks = [], []
        for group in groups:
            def residual(member):
                nodes = jnp.asarray(group.nodes)[member]
                blocks, b, x = current[jnp.asarray(group.buses)[member]], rhs[nodes], solution[nodes]
                fixed, incoming = _member(group.fixed, member), _member(group.incoming, member)
                coefficients = _coefficients(fixed, group.indices, blocks)
                products = coefficients * x[group.columns]
                action = _row_sum(products, group.rows, x.size).at[group.attachment].add(incoming @ y)
                magnitude = _row_sum(jnp.abs(products), group.rows, x.size).at[group.attachment].add(
                    jnp.abs(incoming) @ jnp.abs(y))
                error, scale = b - action, jnp.abs(b) + magnitude
                return error, jnp.all(jnp.isfinite(scale) & (jnp.abs(error) <= 1e-11 * scale))
            error, accurate = mapped(residual, group, scenarios)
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
        return checked(current, rhs, 1)

    @solve.def_vmap
    def batched(size, in_batched, current, rhs):
        axes = tuple(0 if mapped else None for mapped in in_batched)
        return jax.vmap(partial(checked, scenarios=size), in_axes=axes)(current, rhs), True
    return solve
