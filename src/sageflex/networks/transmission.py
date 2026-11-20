"""Transmission network topology, injections and sparse AC power flow."""

from __future__ import annotations

from functools import partial

import chex
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks.linear_solvers import (
    TRANSMISSION_LINEAR_SOLVERS,
    require_sparse_linear_solver,
)
from sageflex.networks.implicit import (
    DEFAULT_NATIVE_ADJOINT_REGULARIZATION, DEFAULT_NATIVE_ADJOINT_TOLERANCE,
)
from sageflex.networks.api import NetworkNumericPrecision, PowerFlowOutput, SolverStatus
from sageflex.networks.transmission_nr_sparse import (
    TransmissionNRSparse,
    TransmissionCase,
    _resolve_case_bus_index,
    make_pv_connection_case,
    load_transmission_case,
    transmission_case_from_ppc,
    transmission_case_from_pandapower,
)


@struct.dataclass
class TransmissionMeasurements:
    """Balanced AC measurements in case bus and branch row order."""

    bus_voltage_pu: chex.Array  # float32 (N_bus,)
    bus_angle_rad: chex.Array  # float32 (N_bus,)
    line_flow_MVA: chex.Array  # float32 (N_line,)
    line_current_A: chex.Array | None = None  # float32 (N_line, 2), from/to


@struct.dataclass
class TransmissionNetwork:
    """Sparse balanced AC Newton solve, with optional PV feeder connections."""

    case_name: str = struct.field(pytree_node=False, default="case14")
    connection_bus: int | tuple[int, ...] | None = struct.field(
        pytree_node=False, default=None
    )
    connection_bus_index: int | tuple[int, ...] = struct.field(
        pytree_node=False, default=()
    )
    base_mva: float = struct.field(pytree_node=False, default=100.0)
    fixed_load_mw: float | tuple[float, ...] = struct.field(pytree_node=False, default=0.0)
    distribution_power_scale: float | tuple[float, ...] = struct.field(pytree_node=False, default=1.0)
    v_min: float = struct.field(pytree_node=False, default=0.94)
    v_max: float = struct.field(pytree_node=False, default=1.06)
    line_mva_limit: float = struct.field(pytree_node=False, default=0.0)
    line_constraint: str = struct.field(pytree_node=False, default="mva")
    current_limit_source: str = struct.field(pytree_node=False, default="disabled")
    transmission_linear_solver: str = struct.field(
        pytree_node=False,
        default="native_gmres",
    )
    solver: object = struct.field(pytree_node=False, default=None)
    branch_from: chex.Array | None = None
    branch_to: chex.Array | None = None
    branch_yff: chex.Array | None = None
    branch_yft: chex.Array | None = None
    branch_ytf: chex.Array | None = None
    branch_ytt: chex.Array | None = None
    branch_current_base_A: chex.Array | None = None  # float64 (N_line, 2)
    line_current_limits_A: chex.Array | None = None  # float32 (N_line, 2)
    p_inj_base: chex.Array | None = None
    q_inj_base: chex.Array | None = None
    pv_idx: chex.Array | None = None
    pq_idx: chex.Array | None = None
    bus_ids: chex.Array | None = None  # int32 (N_bus,), original MATPOWER IDs
    slack_idx: chex.Array | None = None
    source_bus_ids: chex.Array | None = None  # original pandapower bus indices
    source_bus_rows: chex.Array | None = None  # solver row per source bus; -1 if inactive
    voltage_constraint_indices: chex.Array | None = None
    fixed_demand_indices: chex.Array | None = None  # int32 (N_fixed,)
    fixed_p_load_pu: chex.Array | None = None  # float64 (N_fixed,)
    fixed_q_load_pu: chex.Array | None = None  # float64 (N_fixed,)

    @property
    def numeric_precision(self) -> NetworkNumericPrecision:
        return NetworkNumericPrecision(
            boundary_input_dtype="float64",
            solver_real_dtype="float64",
            solver_complex_dtype="complex128",
            boundary_output_dtype="float32",
            requires_jax_x64=True,
        )

    @classmethod
    def create(
        cls,
        *,
        case_name: str = "case14",
        case: TransmissionCase | None = None,
        connection_bus: int | tuple[int, ...] | None = None,
        distribution_base_p_mw: float | tuple[float, ...] = 1.0,
        distribution_power_scale: float | tuple[float | None, ...] | None = None,
        v_min: float = 0.94,
        v_max: float = 1.06,
        line_mva_limit: float | None = None,
        transmission_linear_solver: str = "native_gmres",
        native_adjoint_tolerance: float = DEFAULT_NATIVE_ADJOINT_TOLERANCE,
        native_adjoint_regularization: float = DEFAULT_NATIVE_ADJOINT_REGULARIZATION,
        line_constraint: str = "mva",
        line_current_limits_A: tuple | None = None,
    ) -> "TransmissionNetwork":
        """Build a balanced AC transmission model with fixed PQ/PV/slack buses.

        Parameters
        ----------
        case_name : str, default 'case14'
            Case name. Other pandapower network factories require the optional
            ``power-flow`` extra; see the network reference.
        case : TransmissionCase, optional
            Already converted case, used instead of loading ``case_name``.
        connection_bus : int or tuple of int, optional
            External case bus IDs converted to PV feeder ports. ``None`` keeps
            the original bus types for standalone power flow.
        distribution_base_p_mw : float or tuple of float, default 1.0
            Baseline feeder imports in MW, in connection order, used only to
            derive automatic coupling gains.
        distribution_power_scale : float or tuple of float or None, optional
            Positive coupling gains. Each ``None`` derives gain from the
            connection's original active load divided by its feeder baseline.
        v_min, v_max : float, defaults 0.94, 1.06
            Voltage reference band in pu. Does not constrain Newton iterates.
        line_mva_limit : float, optional
            Uniform apparent-power reference in MVA for environment constraints.
            ``None`` leaves this constraint disabled.
        transmission_linear_solver : str, default 'native_gmres'
            ``native_lu``, ``native_gmres``, ``native_bicgstab``, CPU ``sparsax_klu``, or
            optional CUDA 13 ``spineax_cudss``. Used by Newton and its adjoint.
        native_adjoint_tolerance : float, default 1e-2
            Relative tolerance of the native Krylov adjoint.
            Does not change Newton stopping criteria or direct derivatives.
        native_adjoint_regularization : float, default 1e-5
            Diagonal term added to the native Krylov adjoint Jacobian transpose.
            Zero disables it. Its scale follows the residual coordinates.
        line_constraint : {'mva', 'current'}, default 'mva'
            Environment constraint mode; does not enforce limits in the solve.
        line_current_limits_A : tuple, optional
            Current-mode limits, shape ``(N_line,)`` or ``(N_line, 2)`` for
            from/to ends. ``None`` derives limits from case ratings and base kV.

        Returns
        -------
        network : TransmissionNetwork
            Fixed topology and bus-type model with float64 numerical arrays.
            ``bus_ids`` gives external IDs in solve-vector row order.

        Notes
        -----
        Host-only construction enables JAX x64. It does not run Newton or
        enforce generator reactive limits. Use ``solve_pf`` for the numerical
        solve and inspect its returned convergence status.

        Examples
        --------
        >>> from sageflex.networks import TransmissionNetwork
        >>> network = TransmissionNetwork.create(case_name='case14')
        >>> power_flow = network.solve_pf()
        """
        transmission_linear_solver = require_sparse_linear_solver(
            transmission_linear_solver,
            "transmission_linear_solver",
            TRANSMISSION_LINEAR_SOLVERS,
        )
        if case is None:
            case = load_transmission_case(case_name)
        if connection_bus is not None:
            case = make_pv_connection_case(case_name, connection_bus, case=case)
        single_feeder = isinstance(connection_bus, int)
        connection_buses = (
            ()
            if connection_bus is None
            else (connection_bus,) if single_feeder else connection_bus
        )
        connection_indices = np.asarray(
            [_resolve_case_bus_index(case, bus, case_name) for bus in connection_buses],
            dtype=np.int32,
        )
        connection_loads_mw = case.bus[connection_indices, 2]
        load = np.abs(case.bus[:, 2]) + np.abs(case.bus[:, 3])
        fixed_demand_indices_host = np.asarray(
            [
                int(index)
                for index in np.flatnonzero(load > 0.0)
                if int(index) not in connection_indices
            ],
            dtype=np.int32,
        )
        fixed_p_load_pu = (
            case.bus[fixed_demand_indices_host, 2] / case.base_mva
        )
        fixed_q_load_pu = (
            case.bus[fixed_demand_indices_host, 3] / case.base_mva
        )
        p_inj_generation = np.asarray(case.p_inj).copy()
        q_inj_generation = np.asarray(case.q_inj).copy()
        p_inj_generation[fixed_demand_indices_host] += fixed_p_load_pu
        q_inj_generation[fixed_demand_indices_host] += fixed_q_load_pu
        base_p_mw = np.broadcast_to(distribution_base_p_mw, connection_indices.shape)
        requested_scales = np.broadcast_to(
            np.asarray(distribution_power_scale, dtype=object), connection_indices.shape
        )
        power_scales = []
        for load_mw, baseline, scale in zip(
            connection_loads_mw, base_p_mw, requested_scales, strict=True
        ):
            if scale is None and baseline <= 0.0:
                raise ValueError(
                    "distribution_base_p_mw must be positive for automatic "
                    "scaling."
                )
            power_scales.append(float(load_mw / baseline if scale is None else scale))
        if not np.all(np.isfinite(power_scales)) or np.any(np.asarray(power_scales) <= 0):
            raise ValueError("Each transmission power scale must be finite and positive.")

        if line_constraint not in ("mva", "current"):
            raise ValueError('transmission_line_constraint must be "mva" or "current".')
        # MATPOWER uses line-to-line base kV and three-phase base MVA.
        branch_kv = case.bus[np.stack((case.branch_from, case.branch_to), axis=1), 9]
        current_base = None
        current_limits = None
        current_limit_source = "disabled"
        if np.all(np.isfinite(branch_kv) & (branch_kv > 0.0)):
            current_base = case.base_mva * 1000.0 / (np.sqrt(3.0) * branch_kv)
        if line_constraint == "current":
            if current_base is None:
                raise ValueError(
                    "Current constraints require positive base kV at every branch end; "
                    f"{case_name} lacks these voltages. Use a case with base kV or MVA mode."
                )
            if line_current_limits_A is None:
                ratings = case.branch[:, 5, None]  # RATE_A; zero means unrated.
                current_limits = np.where(
                    ratings > 0, ratings / case.base_mva * current_base, np.inf
                )
                current_limit_source = "case_RATE_A_at_base_kV"
            else:
                current_limits = np.asarray(line_current_limits_A, dtype=np.float64)
                if current_limits.shape == (len(case.branch),):
                    current_limits = np.repeat(current_limits[:, None], 2, axis=1)
                current_limit_source = "explicit_amperes"
            if (
                current_limits.shape != (len(case.branch), 2)
                or np.any(np.isnan(current_limits))
                or np.any(current_limits <= 0)
                or not np.any(np.isfinite(current_limits))
            ):
                raise ValueError(
                    "transmission_line_current_limits_A must give positive limits for "
                    "every branch, shape (N_line,) or (N_line, 2); +inf disables an end."
                )
            with np.errstate(over="ignore", under="ignore"):
                stored_limits = current_limits.astype(np.float32)
            if np.any(
                np.isfinite(current_limits)
                & (~np.isfinite(stored_limits) | (stored_limits <= 0))
            ):
                raise ValueError("Finite current limits must remain positive and finite in float32.")
            if line_mva_limit is not None:
                raise ValueError("Choose current limits or transmission_line_mva_limit, not both.")
        elif line_current_limits_A is not None:
            raise ValueError('Set transmission_line_constraint="current" to use ampere limits.')
        solver = TransmissionNRSparse(
            Ybus=case.ybus,
            P_inj=case.p_inj,
            Q_inj=case.q_inj,
            slack_idx=case.slack_idx,
            pv_idx=case.pv_idx,
            pq_idx=case.pq_idx,
            V_mag_init=case.v_mag_init,
            Theta_init=case.theta_init,
            linear_solver=transmission_linear_solver,
            native_adjoint_tolerance=native_adjoint_tolerance,
            native_adjoint_regularization=native_adjoint_regularization,
        )
        return cls(
            case_name=case_name,
            connection_bus=connection_bus,
            connection_bus_index=(
                int(connection_indices[0])
                if single_feeder
                else tuple(map(int, connection_indices))
            ),
            base_mva=float(case.base_mva),
            fixed_load_mw=(
                float(connection_loads_mw[0])
                if single_feeder
                else tuple(map(float, connection_loads_mw))
            ),
            distribution_power_scale=(
                power_scales[0] if single_feeder else tuple(power_scales)
            ),
            v_min=v_min,
            v_max=v_max,
            line_mva_limit=(0.0 if line_mva_limit is None else line_mva_limit),
            transmission_linear_solver=transmission_linear_solver,
            line_constraint=line_constraint,
            current_limit_source=current_limit_source,
            branch_current_base_A=(
                None
                if current_base is None
                else jnp.asarray(current_base, dtype=jnp.float64)
            ),
            line_current_limits_A=(
                None
                if current_limits is None
                else jnp.asarray(current_limits, dtype=jnp.float32)
            ),
            solver=solver,
            branch_from=jax.device_put(jnp.asarray(case.branch_from, dtype=jnp.int32)),
            branch_to=jax.device_put(jnp.asarray(case.branch_to, dtype=jnp.int32)),
            branch_yff=jax.device_put(
                jnp.asarray(case.branch_yff, dtype=jnp.complex128)
            ),
            branch_yft=jax.device_put(
                jnp.asarray(case.branch_yft, dtype=jnp.complex128)
            ),
            branch_ytf=jax.device_put(
                jnp.asarray(case.branch_ytf, dtype=jnp.complex128)
            ),
            branch_ytt=jax.device_put(
                jnp.asarray(case.branch_ytt, dtype=jnp.complex128)
            ),
            p_inj_base=jax.device_put(jnp.asarray(p_inj_generation, dtype=jnp.float64)),
            q_inj_base=jax.device_put(jnp.asarray(q_inj_generation, dtype=jnp.float64)),
            pv_idx=jax.device_put(jnp.asarray(case.pv_idx, dtype=jnp.int32)),
            pq_idx=jax.device_put(jnp.asarray(case.pq_idx, dtype=jnp.int32)),
            bus_ids=jnp.asarray(case.bus[:, 0], dtype=jnp.int32),
            slack_idx=jnp.asarray(case.slack_idx, dtype=jnp.int32),
            source_bus_ids=(
                None if case.source_bus_ids is None
                else jnp.asarray(case.source_bus_ids, dtype=jnp.int32)
            ),
            source_bus_rows=(
                None if case.source_bus_rows is None
                else jnp.asarray(case.source_bus_rows, dtype=jnp.int32)
            ),
            voltage_constraint_indices=jax.device_put(
                jnp.asarray(case.pq_idx, dtype=jnp.int32)
            ),
            fixed_demand_indices=jax.device_put(
                jnp.asarray(fixed_demand_indices_host, dtype=jnp.int32)
            ),
            fixed_p_load_pu=jax.device_put(
                jnp.asarray(fixed_p_load_pu, dtype=jnp.float64)
            ),
            fixed_q_load_pu=jax.device_put(
                jnp.asarray(fixed_q_load_pu, dtype=jnp.float64)
            ),
        )

    @classmethod
    def from_ppc(cls, case_document, *, case_name="ppc", **solver_options):
        """Construct a transmission model from MATPOWER/PYPOWER case arrays.

        Parameters
        ----------
        case_document : dict
            Case containing ``baseMVA``, ``bus``, ``gen`` and ``branch`` arrays.
        case_name : str, default 'ppc'
            Descriptive name stored with the converted model.
        **solver_options
            Keyword options forwarded to :meth:`create`.

        Returns
        -------
        network : TransmissionNetwork
            Converted model, ready for ``solve_pf``. Conversion runs on the
            host once; input arrays are not read during a compiled solve.
        """
        return cls.create(
            case=transmission_case_from_ppc(case_document),
            case_name=case_name, **solver_options,
        )

    @classmethod
    def from_pandapower(cls, network, *, case_name="pandapower", **solver_options):
        """Convert a balanced pandapower network without running its power flow.

        Parameters
        ----------
        network : pandapowerNet
            Balanced AC network supported by the converter. Requires the
            optional ``power-flow`` extra.
        case_name : str, default 'pandapower'
            Descriptive name for the converted model.
        **solver_options
            Keyword options forwarded to :meth:`create`.

        Returns
        -------
        converted : TransmissionNetwork
            JAX model. ``source_bus_ids`` holds source indices and
            ``source_bus_rows`` maps them to solve rows: ``-1`` for inactive
            buses and repeated rows for fused buses.

        Notes
        -----
        Runs conversion on the host. Topology, taps and bus types remain fixed
        during JAX execution; gradients apply to numerical injections, not
        topology. ZIP, FACTS and AC/DC elements are unsupported. Conversion
        does not establish convergence from a flat start.

        Examples
        --------
        >>> import pandapower.networks as cases
        >>> network = TransmissionNetwork.from_pandapower(cases.case14())
        >>> power_flow = network.solve_pf()
        """
        return cls.create(
            case=transmission_case_from_pandapower(network),
            case_name=case_name, **solver_options,
        )

    def initial_solver_state(self):
        """Return the transmission solver's persistent numerical state."""
        return self.solver.initial_state()

    def to_device(self, device) -> "TransmissionNetwork":
        """Bind this replica's Newton factors without changing the case."""
        return self.replace(solver=self.solver.to_device(device))

    def _branch_flows(
        self,
        voltage: chex.Array,
        angle: chex.Array,
    ) -> tuple[chex.Array, chex.Array | None]:
        complex_voltage = voltage * jnp.exp(1j * angle)
        voltage_from = complex_voltage[self.branch_from]
        voltage_to = complex_voltage[self.branch_to]
        current_from = (
            self.branch_yff * voltage_from + self.branch_yft * voltage_to
        )
        current_to = (
            self.branch_ytf * voltage_from + self.branch_ytt * voltage_to
        )
        power_from = self.base_mva * voltage_from * jnp.conj(current_from)
        power_to = self.base_mva * voltage_to * jnp.conj(current_to)
        apparent_power = jnp.maximum(
            jnp.abs(power_from), jnp.abs(power_to)
        ).astype(jnp.float32)
        current = None
        if self.branch_current_base_A is not None:
            current = (
                jnp.stack((jnp.abs(current_from), jnp.abs(current_to)), axis=1)
                * self.branch_current_base_A
            ).astype(jnp.float32)
        return apparent_power, current

    def specified_power(
        self,
        fixed_demand_scale: chex.Array | None = None,
    ) -> tuple[chex.Array, chex.Array]:
        """Return net specified injections: generation minus fixed consumption.

        Parameters
        ----------
        fixed_demand_scale : array, shape (N_fixed,), optional
            Dimensionless load multipliers in ``fixed_demand_indices`` order.
            Defaults to ones.

        Returns
        -------
        p_inj_pu, q_inj_pu : float64 array, shape (N_bus,)
            Active/reactive injections in pu on ``base_mva``, in ``bus_ids``
            row order. Slack P/Q and PV Q are placeholders, not specified
            equations. ``solve_pf`` determines those quantities.

        Examples
        --------
        >>> p, q = network.specified_power()
        >>> power_flow = network.solve_pf(p * 0.99, q)
        """
        if fixed_demand_scale is None:
            fixed_demand_scale = jnp.ones(
                (int(self.fixed_demand_indices.shape[0]),),
                dtype=jnp.float64,
            )
        p_inj = self.p_inj_base.at[self.fixed_demand_indices].add(
            -self.fixed_p_load_pu * fixed_demand_scale
        )
        q_inj = self.q_inj_base.at[self.fixed_demand_indices].add(
            -self.fixed_q_load_pu * fixed_demand_scale
        )
        return p_inj, q_inj

    @partial(
        jax.jit,
        static_argnames=("max_iterations", "convergence_tolerance"),
    )
    def solve_pf(
        self,
        p_inj_pu: chex.Array | None = None,
        q_inj_pu: chex.Array | None = None,
        *,
        initial_voltage_pu: chex.Array | None = None,
        initial_angle_rad: chex.Array | None = None,
        solver_state: object | None = None,
        max_iterations: int = 100,
        convergence_tolerance: float = 1.0e-5,
        adjoint_diagnostic: chex.Array | None = None,
    ) -> PowerFlowOutput:
        """Solve balanced AC power flow with residual-controlled Newton iterations.

        Parameters
        ----------
        p_inj_pu, q_inj_pu : float64 array, shape (N_bus,), optional
            Generation-positive injections in pu on ``base_mva``. Row order
            follows ``bus_ids``. Each omitted array uses ``specified_power()``.
            Only non-slack P and PQ-bus Q enter the mismatch; PV magnitudes
            and slack voltage/angle retain their case setpoints.
        initial_voltage_pu, initial_angle_rad : array, shape (N_bus,), optional
            Initial PQ magnitudes in pu and non-slack angles in radians, in
            bus order. Omitted components use the case initial values. Each
            member of a vmap may provide its own guesses.
        solver_state : PyTree, optional
            Returned numerical factors from an earlier call at the same batch
            layout. ``None`` initializes factors. Native and CPU KLU paths
            use ``()``. Reuse cuDSS state to avoid rebuilding factor storage.
        max_iterations : int, default 100
            Static maximum Newton updates, not a fixed work count. Changing
            this value can recompile the function.
        convergence_tolerance : float, default 1e-5
            Static maximum absolute P/Q mismatch in pu. The loop stops when
            the mismatch meets this tolerance or reaches the iteration cap.
        adjoint_diagnostic : float32 scalar, optional
            Zero probe for first-order pre-clearing NaN/Inf adjoint reports.
            Its diagnostic cotangent is not a physical sensitivity.

        Returns
        -------
        power_flow : PowerFlowOutput
            Float32 solved slack generation in kW/kVAr; convergence, pu residual
            and actual Newton count; float32 ``bus_voltage_pu`` and
            ``bus_angle_rad`` of shape ``(N_bus,)``, and ``line_flow_MVA`` of
            shape ``(N_line,)``. Two-ended ``line_current_A`` has shape
            ``(N_line, 2)`` when case base voltages are available, else ``None``.
            Pass the returned ``solver_state`` to the next call.

        Notes
        -----
        Automatically JIT-compiled, with float64/complex128 solver arithmetic.
        Supports ``vmap`` and implicit reverse-mode gradients through the
        converged equations. Krylov adjoints default to ``tol=1e-2`` and
        ``+1e-5 I``; construction-time native adjoint options override these.
        All backends clear NaN/Inf adjoint components. An optional zero scalar
        ``adjoint_diagnostic`` collects their pre-clearing anomaly flag as a
        first-order diagnostic cotangent. Finite gradients do not certify sensitivity
        accuracy. No Q-limit switching or OPF
        occurs. A caller may use a previous solution as an explicit guess.

        Examples
        --------
        >>> power_flow = network.solve_pf()
        >>> next_flow = network.solve_pf(solver_state=power_flow.solver_state)
        """
        if p_inj_pu is None or q_inj_pu is None:
            case_p, case_q = self.specified_power()
            if p_inj_pu is None:
                p_inj_pu = case_p
            if q_inj_pu is None:
                q_inj_pu = case_q
        voltage, angle, residual, iterations, solver_state = (
            self.solver.solve_with_state(
                p_inj_pu,
                q_inj_pu,
                solver_state,
                initial_voltage_pu=initial_voltage_pu,
                initial_angle_rad=initial_angle_rad,
                max_iterations=max_iterations,
                convergence_tolerance=convergence_tolerance,
                adjoint_diagnostic=adjoint_diagnostic,
            )
        )
        line_flow_mva, line_current = self._branch_flows(voltage, angle)
        residual = jnp.asarray(residual, dtype=jnp.float32)
        measurements = TransmissionMeasurements(
            bus_voltage_pu=voltage.astype(jnp.float32),
            bus_angle_rad=angle.astype(jnp.float32),
            line_flow_MVA=line_flow_mva,
            line_current_A=line_current,
        )
        finite = jnp.all(jnp.isfinite(voltage)) & jnp.all(jnp.isfinite(angle))
        finite &= jnp.all(jnp.isfinite(line_flow_mva)) & jnp.isfinite(residual)
        if line_current is not None:
            finite &= jnp.all(jnp.isfinite(line_current))
        # Compute slack injection from the solved voltages, not specified P/Q.
        complex_voltage = voltage * jnp.exp(1j * angle)
        bus_current = self.solver.Ybus_real_sparse @ complex_voltage + 1j * (
            self.solver.Ybus_imag_sparse @ complex_voltage
        )
        slack_power = (
            self.base_mva
            * complex_voltage[self.slack_idx]
            * jnp.conj(bus_current[self.slack_idx])
        )
        return PowerFlowOutput(
            solver_state=solver_state,
            substation_p_kW=(jnp.real(slack_power).sum() * 1000.0).astype(jnp.float32),
            substation_q_kVAr=(jnp.imag(slack_power).sum() * 1000.0).astype(
                jnp.float32
            ),
            status=SolverStatus(
                converged=finite & (residual <= convergence_tolerance),
                residual=residual,
                iterations=jnp.asarray(iterations, dtype=jnp.int32),
            ),
            measurements=measurements,
        )
