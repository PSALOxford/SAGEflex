# Installation

SAGEflex requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Start by cloning the repository.

```shell
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

## Choose a backend

Choose the hardware that will run SAGEflex. Run the commands from the
repository root with any other virtual environment deactivated.

<div class="sf-install">

<div class="sf-recipe sf-cpu">

**CPU · Linux x86-64**

```shell
uv sync --locked --dev
```

</div>

<div class="sf-recipe sf-mac">

**CPU · macOS on Apple silicon**

The prebuilt `sparsax` package requires macOS 15 or later.

```shell
uv sync --locked --dev
```

</div>

<div class="sf-recipe sf-windows">

**CPU · Windows x86-64 · PowerShell**

Install the [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with **Desktop development with C++** and the Windows SDK. These options
let uv compile PyMetis from source with MSVC. JAX on Windows is experimental.

```powershell
uv sync --locked --dev --python 3.12 --extra metis `
  --config-settings-package pymetis:setup-args=--vsenv `
  --config-settings-package 'pymetis:setup-args=-Dc_args=/DWIN32 /DUSE_GKREGEX /FImath.h /D__thread=__declspec(thread)'
```

</div>

<div class="sf-recipe sf-arm">

**CPU · Linux ARM64**

Install C and C++ compilers so uv can build PyMetis from source.

```shell
uv sync --locked --dev --extra metis
```

</div>

<div class="sf-recipe sf-cuda12">

**NVIDIA GPU · Linux x86-64 · CUDA 12**

```shell
uv sync --locked --dev --extra cuda12
```

</div>

<div class="sf-recipe sf-cuda12-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 12**

Install C and C++ compilers for PyMetis.

```shell
uv sync --locked --dev --extra metis --extra cuda12
```

</div>

<div class="sf-recipe sf-cuda13">

**NVIDIA GPU · Linux x86-64 · CUDA 13**

```shell
uv sync --locked --dev
uv pip install "jax[cuda13]==0.11.1"
```

</div>

<div class="sf-recipe sf-cuda13-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 13**

Load C and C++ compilers for PyMetis on ARM64 hosts such as NVIDIA GH200.

```shell
uv sync --locked --dev --extra metis
uv pip install "jax[cuda13]==0.11.1"
```

</div>

<div class="sf-recipe sf-cudss">

**NVIDIA GPU · Linux x86-64 · CUDA 13 with cuDSS**

SAGEflex uses its JAX-native power flow solver by default. It also supports
cuDSS, NVIDIA's GPU solver for sparse linear systems, through
[SpineAX](https://github.com/johnviljoen/spineax).

SpineAX requires an NVIDIA GPU of the Turing generation or newer.

```shell
uv sync --locked --dev --extra cuda13-spineax
```

To use cuDSS, change the linear solver from `native_lu` to `spineax_cudss`
in your network configuration.

</div>

<div class="sf-recipe sf-cudss-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 13 with cuDSS**

SAGEflex uses its JAX-native power flow solver by default. It also supports
cuDSS, NVIDIA's GPU solver for sparse linear systems, through
[SpineAX](https://github.com/johnviljoen/spineax).

On ARM64 hosts such as GH200, load C and C++ compilers for PyMetis and SpineAX.
The first command installs cuDSS and skips the x86-64 SpineAX wheel.
The next two commands install the build tools and compile SpineAX from source.

```shell
uv sync --locked --dev --extra metis --extra cuda13-spineax \
  --no-install-package spineax
uv pip install "cmake>=3.26" ninja scikit-build-core nanobind
uv pip install --no-build-isolation --no-deps \
  "spineax @ git+https://github.com/johnviljoen/spineax.git@v0.0.5"
```

To use cuDSS, change the linear solver from `native_lu` to `spineax_cudss`
in your network configuration.

</div>

<div class="sf-recipe sf-amd">

**AMD GPU · Linux x86-64 · ROCm 7**

Install [ROCm 7](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
for your GPU first. The second command installs the matching JAX plugin.

```shell
uv sync --locked --dev
uv pip install "jax[rocm7-local]==0.11.1"
```

</div>

<div class="sf-recipe sf-tpu">

**Google TPU · Linux x86-64**

Run on a [Cloud TPU VM](https://docs.jax.dev/en/latest/installation.html#google-cloud-tpu)
with glibc 2.31 or later. Check [double precision on TPU](concepts/sparse-power-flow.md#hardware-and-precision)
before running AC power flow.

```shell
uv sync --locked --dev --extra tpu
```

</div>

</div>

## Verify the installation

Check that JAX lists the device you selected. If you see only `CpuDevice`
on an accelerator host, check the [JAX platform requirements](https://docs.jax.dev/en/latest/installation.html)
before running a benchmark.

```shell
uv run --no-sync python -c "import jax, pymetis; print(jax.devices())"
```

All options above include PyMetis for [sparse transmission ordering](reference/networks.md).
On Windows or Linux ARM64 without a compiler, `uv sync --locked --dev` gives a
CPU installation with greedy ordering. Omit `, pymetis` from the check in that case.

If your instructions include `uv pip install`, repeat those commands after
`uv sync` to restore the selected packages.

## Available networks

The standard installation provides [46 distribution networks](tutorials/5_standalone_power_flow.ipynb),
including IEEE13, IEEE123, IEEE8500 and EULV. To list their names, run

```shell
uv run --no-sync python -c "from sageflex.networks import DistributionNetwork; print(DistributionNetwork.available_networks())"
```

For the [IEEE8500 reference case](reference/networks.md#ieee8500), set
`feeder_base_load_scale=0.2` to match the load at which the regulator taps
and capacitors were fixed.

SAGEflex installs **pandapower** and **PYPOWER** by default. You can
load transmission cases such as `case14`, `case30`, `case118` and `case300`,
or [import a balanced AC network from pandapower](how-to/solve-power-flow.md#use-another-feeder-or-a-pandapower-network).

## Command line and tracking

```shell
uv run sageflex --help
```

For optional W&B tracking, add `--extra tracking` to your selected
`uv sync` command. Keep the platform options and rerun the full sequence.

## Next steps

Follow the {doc}`quickstart` to prepare data, train, evaluate, and plot on CPU.
Contributors should use
{doc}`contributing` for targeted tests and documentation builds.

```{toctree}
:maxdepth: 1
:hidden:

quickstart
Standalone power flow <how-to/solve-power-flow>
Training <training>
Evaluation and replay <evaluation>
Parameter sweeps <sweeps-and-tracking>
API status <api-stability>
Contributing <contributing>
```
