"""Manual sparse transmission NR benchmark against pandapower.

Run with:
    uv run python tests/manual/test_transmission_nr_pandapower.py
"""

from __future__ import annotations

import argparse
import copy
import time
import warnings

import jax
import numpy as np

from sageflex.networks.transmission_nr_sparse import TransmissionNRSparse


DEFAULT_CASES = ["case14", "case24_ieee_rts", "case118"]
DEFAULT_BATCH_SIZES = [1, 100, 500, 1000]
RUNPP_KWARGS = dict(
    algorithm="nr",
    calculate_voltage_angles=True,
    init="flat",
    max_iteration=10,
    tolerance_mva=1e-8,
    enforce_q_lims=False,
    voltage_depend_loads=False,
    distributed_slack=False,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Sparse JAX NR vs pandapower benchmark.")
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pandapower-numba", action="store_true")
    return parser.parse_args()


def import_pandapower():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pandapower as pp
            import pandapower.networks as nw
    except Exception as exc:
        print(f"SKIP: pandapower is unavailable in this environment: {exc}")
        return None, None
    return pp, nw


def runpp_with_fallback(pp, net, use_numba: bool):
    kwargs = dict(RUNPP_KWARGS, numba=use_numba)
    try:
        pp.runpp(net, **kwargs)
    except Exception:
        if not use_numba:
            raise
        kwargs["numba"] = False
        pp.runpp(net, **kwargs)
    return bool(getattr(net, "converged", False))


def make_solver_from_pp_net(pp, net, use_numba: bool):
    runpp_with_fallback(pp, net, use_numba)
    ppc = net._ppc
    ybus = ppc["internal"]["Ybus"]
    sbus = ppc["internal"]["Sbus"]
    p_inj = np.real(sbus)
    q_inj = np.imag(sbus)
    bus_types = ppc["internal"]["bus"][:, 1]
    pq_idx = np.where(bus_types == 1)[0]
    pv_idx = np.where(bus_types == 2)[0]
    slack_idx = np.where(bus_types == 3)[0]
    v0 = ppc["internal"]["V"]

    v_mag_init = np.ones_like(bus_types, dtype=np.float64)
    theta_init = np.zeros_like(bus_types, dtype=np.float64)
    v_mag_init[pv_idx] = np.abs(v0)[pv_idx]
    v_mag_init[slack_idx] = np.abs(v0)[slack_idx]
    theta_init[slack_idx] = np.angle(v0)[slack_idx]

    solver = TransmissionNRSparse(
        Ybus=ybus,
        P_inj=p_inj,
        Q_inj=q_inj,
        slack_idx=slack_idx,
        pv_idx=pv_idx,
        pq_idx=pq_idx,
        V_mag_init=v_mag_init,
        Theta_init=theta_init,
    )
    return solver, p_inj, q_inj, v0


def generate_batch_multipliers(rng, batch_size: int, num_loads: int):
    return rng.uniform(0.8, 1.2, size=(batch_size, num_loads))


def generate_jax_inputs(net, multipliers, p_inj_nominal, q_inj_nominal):
    batch_size, num_loads = multipliers.shape
    p_batch = np.tile(p_inj_nominal, (batch_size, 1))
    q_batch = np.tile(q_inj_nominal, (batch_size, 1))
    ext2int = net._pd2ppc_lookups["bus"]
    int_buses = ext2int[net.load.bus.values]
    base_mva = float(net.sn_mva)
    p_load_base = net.load.p_mw.values
    q_load_base = net.load.q_mvar.values

    for i in range(batch_size):
        delta_p = p_load_base * (multipliers[i] - 1.0) / base_mva
        delta_q = q_load_base * (multipliers[i] - 1.0) / base_mva
        for load_idx, bus_idx in enumerate(int_buses):
            p_batch[i, bus_idx] -= delta_p[load_idx]
            q_batch[i, bus_idx] -= delta_q[load_idx]
    return p_batch, q_batch


def make_pp_nets(pp, base_net, multipliers, use_numba: bool):
    nets = []
    converged = []
    for scale in multipliers:
        net_i = copy.deepcopy(base_net)
        net_i.load.p_mw = base_net.load.p_mw.values * scale
        net_i.load.q_mvar = base_net.load.q_mvar.values * scale
        converged.append(runpp_with_fallback(pp, net_i, use_numba))
        nets.append(net_i)
    return nets, np.asarray(converged, dtype=bool)


def extract_internal_results(pp_nets, fallback_v):
    fallback_vmag = np.abs(fallback_v)
    fallback_theta = np.angle(fallback_v)
    v_rows = []
    theta_rows = []
    available = []
    for net in pp_nets:
        internal = getattr(net, "_ppc", {}).get("internal", {})
        v = internal.get("V")
        if v is None:
            v_rows.append(fallback_vmag)
            theta_rows.append(fallback_theta)
            available.append(False)
        else:
            v_rows.append(np.abs(v))
            theta_rows.append(np.angle(v))
            available.append(True)
    return (
        np.asarray(v_rows, dtype=np.float64),
        np.asarray(theta_rows, dtype=np.float64),
        np.asarray(available, dtype=bool),
    )


def benchmark_case(
    pp,
    nw,
    case_name: str,
    batch_sizes,
    max_iterations: int,
    seed: int,
    use_numba: bool,
):
    print(f"\n=== {case_name} ===")
    base_net = getattr(nw, case_name)()
    solver, p_nom, q_nom, v0 = make_solver_from_pp_net(pp, base_net, use_numba)
    rng = np.random.default_rng(seed)

    for batch_size in batch_sizes:
        multipliers = generate_batch_multipliers(rng, batch_size, len(base_net.load))
        p_batch, q_batch = generate_jax_inputs(base_net, multipliers, p_nom, q_nom)

        t0 = time.perf_counter()
        pp_nets, pp_converged = make_pp_nets(pp, base_net, multipliers, use_numba)
        pp_time = time.perf_counter() - t0
        v_pp, theta_pp, pp_available = extract_internal_results(pp_nets, fallback_v=v0)

        t0 = time.perf_counter()
        v_compile, _, _, _ = solver.solve_batch(
            p_batch,
            q_batch,
            max_iterations=max_iterations,
            use_vmap=True,
        )
        v_compile.block_until_ready()
        jax_time_incl_jit = time.perf_counter() - t0

        t0 = time.perf_counter()
        v_jax, theta_jax, _, _ = solver.solve_batch(
            p_batch,
            q_batch,
            max_iterations=max_iterations,
            use_vmap=True,
        )
        v_jax.block_until_ready()
        jax_time_excl_jit = time.perf_counter() - t0
        jax_jit_time = max(0.0, jax_time_incl_jit - jax_time_excl_jit)

        mismatch = np.asarray(
            solver.mismatch_inf_norm_batch(v_jax, theta_jax, p_batch, q_batch),
            dtype=np.float64,
        )
        v_jax_np = np.asarray(v_jax, dtype=np.float64)
        theta_jax_np = np.asarray(theta_jax, dtype=np.float64)
        valid = pp_converged & pp_available
        if np.any(valid):
            max_v_err = float(np.max(np.abs(v_jax_np[valid] - v_pp[valid])))
            max_theta_err = float(np.max(np.abs(theta_jax_np[valid] - theta_pp[valid])))
        else:
            max_v_err = float("nan")
            max_theta_err = float("nan")

        print(
            "batch={batch:<6d} pp_time={pp_ms:>10.2f} ms "
            "jax_time_excl_jit={jax_ms:>10.2f} ms "
            "jax_jit_time={jax_jit_ms:>10.2f} ms "
            "jax_speedup_excl_jit={speedup_excl:>8.2f}x "
            "jax_speedup_incl_jit={speedup_incl:>8.2f}x "
            "conv={conv}/{total} "
            "max|dV|={dv:.3e} max|dTheta|={dt:.3e} max_mismatch={mis:.3e}".format(
                batch=batch_size,
                pp_ms=pp_time * 1000.0,
                jax_ms=jax_time_excl_jit * 1000.0,
                jax_jit_ms=jax_jit_time * 1000.0,
                speedup_excl=pp_time / max(jax_time_excl_jit, 1e-12),
                speedup_incl=pp_time / max(jax_time_incl_jit, 1e-12),
                conv=int(np.sum(valid)),
                total=batch_size,
                dv=max_v_err,
                dt=max_theta_err,
                mis=float(np.max(mismatch)),
            )
        )


def main():
    args = parse_args()
    pp, nw = import_pandapower()
    if pp is None:
        return 0
    print(f"JAX backend: {jax.default_backend()} | x64={jax.config.read('jax_enable_x64')}")
    for case_name in args.cases:
        benchmark_case(
            pp=pp,
            nw=nw,
            case_name=case_name,
            batch_sizes=args.batch_sizes,
            max_iterations=args.max_iterations,
            seed=args.seed,
            use_numba=args.pandapower_numba,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
