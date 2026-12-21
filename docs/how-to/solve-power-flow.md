# Solve power flow without an environment

Create a network and call `solve_pf`. You can compute voltages, line
flows and their sensitivities without agents, a dataset or a training run.

The default is `native_lu` for both forward solves and implicit gradients.
This [native JAX solver](../concepts/sparse-power-flow.md) does not
depend on CUDA. Distribution uses sparse Y (`implicit_zbus`);
transmission uses Newton–Raphson with direct linear solves.
Krylov methods remain optional prototypes; see
{doc}`../reproducibility/power-flow-solvers` for their performance limitations.

The {doc}`power flow tutorial <../tutorials/5_standalone_power_flow>` shows how to
set P and Q directly or scale a case load. Each example prints the solution,
sensitivities and JAX native times for the forward and reverse passes.

Built-in `solve_pf` methods compile automatically. Call them directly; you do
not need `jax.jit(network.solve_pf)`. The first call compiles, and later calls
with the same shapes, dtypes and static settings reuse the compiled code.
`jax.vmap` and `jax.grad` compose with these methods. You can still JIT a
larger training or analysis function to compile its other operations too.

[Install SAGEflex](../installation.md) and activate the environment.
Download {download}`solve_power_flow.py <../examples/solve_power_flow.py>`
and run it in the download directory.

```shell
python solve_power_flow.py
```

The example solves IEEE13, case14, and a two-feeder coupled case. It also shows
explicit load arrays, automatic compilation, `vmap`, a load sensitivity, and
solver-state reuse.
Convergence, residuals, and iteration counts are returned by the solver;
their numerical values depend on the operating point and backend.

```{literalinclude} ../examples/solve_power_flow.py
:language: python
```

## Choose physical inputs

- Distribution meter powers are consumption-positive kW/kVAr. A model with no
  meters solves its fixed case loads. Optional complex `wye_load_kVA` and
  `delta_load_kVA` arrays replace those case loads; meter powers are then added.
- Transmission `p_inj_pu` and `q_inj_pu` are generation-positive net injections.
  Multiply by `network.base_mva` to obtain MW/MVAr. Omit them to use the case
  setpoints. `network.bus_ids` maps array rows to external case bus IDs.
- Coupled models take distribution meter powers and separate dimensionless
  distribution/transmission fixed-demand multipliers. Each feeder's active
  import replaces a transmission load through the configured coupling scale.
  Reactive power and voltage do not feed back into another feeder solve.

Use the same `distribution_power_flow`, `distribution_linear_solver`, and
`distribution_derivative` options as the environment configurations. For
transmission, set `transmission_linear_solver` when creating the model.
See {doc}`../reference/networks` for supported combinations, units, and shapes.

## Use another feeder or a pandapower network

`DistributionNetwork.available_networks()` lists the complete bundled feeder
models. Pass a returned name to `DistributionNetwork.create(network_name=...)`.
The list includes the IEEE cases, EULV and the `n1_1` through `n10_6` CSV
exports that are present in the package; it is not an arbitrary DSS importer.
Distribution voltage magnitudes use each bus's nominal line-to-neutral base,
including buses on the secondary side of a transformer.

The standard installation includes pandapower and PYPOWER. Download
{download}`solve_pandapower.py <../examples/solve_pandapower.py>` to
solve a balanced AC network.

```shell
python solve_pandapower.py
```

The example imports case39 on the host. Only SAGEflex/JAX executes the
subsequent solves and derivatives:

```{literalinclude} ../examples/solve_pandapower.py
:language: python
```

If you selected [CUDA 13 with cuDSS](../installation.md#choose-a-backend)
for an NVIDIA GPU, use the same script with the cuDSS solver.

```shell
python solve_pandapower.py --solver spineax_cudss
```

Use `TransmissionNetwork.from_pandapower(your_network, ...)` for a network
you built or modified. `from_ppc(case_dictionary, ...)` accepts MATPOWER/
PYPOWER arrays directly. `create(case_name=...)` also
accepts zero-argument factories from `pandapower.networks`; the four existing
case14/30/118/300 names retain their original case data. Import the pandapower
object explicitly when you need exactly that package's version of a case.

The converted model keeps fixed PQ, PV and slack buses, tap ratios, phase
shifts, shunts and asymmetric branch impedances. Controllers are not executed.
ZIP loads, FACTS and AC/DC converter equations are not implemented and are
rejected rather than silently replaced. Solvers do not enforce generator
reactive limits or change bus types. A supported case can still fail to
converge at a given operating point or initialization.

`source_bus_ids` and `source_bus_rows` map original pandapower bus indices
to solve-vector rows. Fused buses share a row; inactive/disconnected buses
map to `-1`. `bus_ids` alone describes the converted case, not the original
pandapower index. Topology conversion is not differentiable; continuous
specified injections are differentiable on converged roots with valid
adjoints.

## Native sparse direct transmission solves

Select `native_lu` to run Newton with standard JAX operations on the target
device. Each environment can supply its own voltage start and injections.

```python
import jax
import jax.numpy as jnp
from sageflex.networks import TransmissionNetwork

network = TransmissionNetwork.create(case_name="case14", transmission_linear_solver="native_lu")
p, q = network.specified_power()
base = network.solve_pf().measurements
voltage = jnp.stack((base.bus_voltage_pu, base.bus_voltage_pu + 0.01))
angle = jnp.stack((base.bus_angle_rad, base.bus_angle_rad - 0.02))
p_batch, q_batch = jnp.stack((p, p * 1.01)), jnp.stack((q, q * 1.01))

def solve_one(pi, qi, vi, ai):
    return network.solve_pf(pi, qi, initial_voltage_pu=vi, initial_angle_rad=ai)

flow = jax.vmap(solve_one)(p_batch, q_batch, voltage, angle)
print(flow.status.iterations, flow.status.residual)
```

Use `jax.jit(jax.vmap(solve_one))` to solve a full batch in one call. The four
input arrays each have shape `(scenarios, buses)`. Current paper comparisons
run through `demonstration_projects/case_study_2/scripts/run.py`; see the
{download}`protocol and commands <../../demonstration_projects/PAPER.md>`.
The earlier PEGASE 9241 initialization probe is a different, historical protocol,
not a current benchmark entry.

## Native sparse direct distribution solves

To run distribution with standard JAX sparse direct solves on the selected
device, construct the feeder once and use it for subsequent load scenarios.

```python
from sageflex.networks import DistributionNetwork

feeder = DistributionNetwork.create(
    network_name="ieee123",
    distribution_power_flow="implicit_zbus",
    distribution_linear_solver="native_lu",
)
flow = feeder.solve_pf()
```

The feeder reuses its fixed admittance factors. The implicit gradient uses
the complete KCL Jacobian at the current operating point.

## CPU sparse direct solves with KLU

KLU is installed with SAGEflex. Download
{download}`solve_cpu_sparse.py <../examples/solve_cpu_sparse.py>` and
run it in the CPU environment. On an accelerator host, set
`JAX_PLATFORMS=cpu` before starting Python.

```shell
python solve_cpu_sparse.py
```

Select `transmission_linear_solver="sparsax_klu"` for Newton--Raphson on CPU.
For distribution, select both `distribution_power_flow="implicit_zbus"` and
`distribution_linear_solver="sparsax_klu"`; the derivative remains `implicit`.
These choices also work in the corresponding environment parameters.
The defaults do not change, and this backend does not run on a GPU.

```{literalinclude} ../examples/solve_cpu_sparse.py
:language: python
```

SAGEflex pins sparsax 0.12.0 and requires JAX/JAXlib 0.11.1 or later in the
supported 0.11 series. The tested Linux/Python 3.12 wheel includes its native
libraries. Other platforms may need a C++ toolchain and SuiteSparse to build
from source; see the [upstream installation notes](https://github.com/knaaptime/sparsax#installation).
sparsax's own source is BSD-3-Clause, but its compiled distribution links
SuiteSparse components with separate license terms. See its
[binary distribution notice](https://github.com/knaaptime/sparsax/blob/main/NOTICE.md).
SAGEflex does not vendor those binaries or change their licenses.

Set `SPARSAX_NUM_THREADS` before starting Python to control sparsax's CPU batch
worker count. Run artifacts capture this setting. More threads are not always
faster: measure the complete workload at your batch size. CPU measurements
and memory boundaries are in {doc}`../reproducibility/network-coverage`.

## Inspect or reuse a solution

Every solve returns a `PowerFlowOutput` with `status`, typed `measurements`,
`substation_p_kW`, `substation_q_kVAr` and `solver_state`. The solver leaves
the network object unchanged.

For a transmission solve with cuDSS, pass the returned `solver_state` to the
next call with the same batch layout to reuse factor storage. In a coupled
network this applies to the transmission component. Distribution solves
return `()` with every backend. Native and CPU KLU transmission solves also
return `()`. KLU manages its numeric cache internally.

Transmission solves start from the case voltages by default. To start a
standalone transmission solve from a previous solution, pass its voltage
magnitudes and angles as `initial_voltage_pu` and `initial_angle_rad`.

Check `status.converged` before interpreting results or derivatives. A failed
solve retains its actual arrays; it does not return the previous successful
voltage. Implicit differentiation requires a converged forward solve and a
valid adjoint. It is not a feasibility or stability guarantee.

The internal PF arithmetic uses float64/complex128. Public measurements and
status residuals remain float32, as in the environments. This interface does
not add pandapower's network editing, controller, or equipment-model APIs.

The EULV CSV source's `pu` setting is now retained. The four-bus transformer
case also uses the secondary bus's 4.16 kV line-to-line nominal base, rather
than the former high-side base. These correct source and unit handling; they
can change results for studies that used those cases through the old loader.

Next: {doc}`add-network` for a custom model, or
{doc}`../reproducibility/power-flow-solvers` for measured solver trade-offs.
