# Installation

SAGEflex requires Python 3.12 or later. For this source release, clone the
repository once. Choose [uv](https://docs.astral.sh/uv/getting-started/installation/)
to use the lockfile or pip to install into an activated virtual environment.

```shell
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

## Choose a backend

Select the hardware and package manager. Run the commands from the repository
root. With uv, deactivate any other virtual environment first. With pip,
activate a fresh Python 3.12 environment first. Both options install this
checkout in editable mode so `sageflex init --demo` can use local projects.

<div class="sf-install">

<div class="sf-recipe sf-cpu">

**CPU · Linux x86-64**

<div class="sf-uv">

```shell
uv sync --locked --no-dev
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e .
```

</div>

</div>

<div class="sf-recipe sf-mac">

**CPU · macOS on Apple silicon**

The prebuilt `sparsax` package requires macOS 15 or later.

<div class="sf-uv">

```shell
uv sync --locked --no-dev
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e .
```

</div>

</div>

<div class="sf-recipe sf-windows">

**CPU · Windows x86-64 · PowerShell**

Install the [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with **Desktop development with C++** and the Windows SDK. These options
let you compile PyMetis from source with MSVC. JAX on Windows is experimental.

<div class="sf-uv">

```powershell
uv sync --locked --no-dev --python 3.12 --extra metis `
  --config-settings-package pymetis:setup-args=--vsenv `
  --config-settings-package 'pymetis:setup-args=-Dc_args=/DWIN32 /DUSE_GKREGEX /FImath.h /D__thread=__declspec(thread)'
```

</div>

<div class="sf-pip">

```powershell
python -m pip install "pymetis>=2025.2.2" `
  --config-settings=setup-args=--vsenv `
  --config-settings='setup-args=-Dc_args=/DWIN32 /DUSE_GKREGEX /FImath.h /D__thread=__declspec(thread)'
python -m pip install -e ".[metis]"
```

</div>

</div>

<div class="sf-recipe sf-arm">

**CPU · Linux ARM64**

Install C and C++ compilers to build PyMetis from source.

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra metis
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[metis]"
```

</div>

</div>

<div class="sf-recipe sf-cuda12">

**NVIDIA GPU · Linux x86-64 · CUDA 12**

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra cuda12
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[cuda12]"
```

</div>

</div>

<div class="sf-recipe sf-cuda12-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 12**

Install C and C++ compilers for PyMetis.

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra metis --extra cuda12
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[metis,cuda12]"
```

</div>

</div>

<div class="sf-recipe sf-cuda13">

**NVIDIA GPU · Linux x86-64 · CUDA 13**

<div class="sf-uv">

```shell
uv sync --locked --no-dev
uv pip install "jax[cuda13]==0.11.1"
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e . "jax[cuda13]==0.11.1"
```

</div>

</div>

<div class="sf-recipe sf-cuda13-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 13**

Load C and C++ compilers for PyMetis on ARM64 hosts such as NVIDIA GH200.

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra metis
uv pip install "jax[cuda13]==0.11.1"
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[metis]" "jax[cuda13]==0.11.1"
```

</div>

</div>

<div class="sf-recipe sf-cudss">

**NVIDIA GPU · Linux x86-64 · CUDA 13 with cuDSS**

SAGEflex uses its JAX-native power flow solver by default. It also supports
cuDSS, NVIDIA's GPU solver for sparse linear systems, through
[SpineAX](https://github.com/johnviljoen/spineax).

SpineAX requires an NVIDIA GPU of the Turing generation or newer.

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra cuda13-spineax
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[cuda13-spineax]"
```

</div>

To use cuDSS, change the linear solver from `native_lu` to `spineax_cudss`
in your network configuration.

</div>

<div class="sf-recipe sf-cudss-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 13 with cuDSS**

SAGEflex uses its JAX-native power flow solver by default. It also supports
cuDSS, NVIDIA's GPU solver for sparse linear systems, through
[SpineAX](https://github.com/johnviljoen/spineax).

On ARM64 hosts such as GH200, load C and C++ compilers for PyMetis and SpineAX.
The commands install cuDSS and compile SpineAX from source for ARM64.

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra metis --extra cuda13-spineax \
  --no-install-package spineax
uv pip install "cmake>=3.26" ninja scikit-build-core nanobind
uv pip install --no-build-isolation --no-deps \
  "spineax @ git+https://github.com/johnviljoen/spineax.git@v0.0.5"
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[metis]" "jax[cuda13]==0.11.1" nvidia-cudss-cu13 nvidia-cusparse
python -m pip install "cmake>=3.26" ninja scikit-build-core nanobind
python -m pip install --no-build-isolation \
  "spineax @ git+https://github.com/johnviljoen/spineax.git@v0.0.5"
```

</div>

To use cuDSS, change the linear solver from `native_lu` to `spineax_cudss`
in your network configuration.

</div>

<div class="sf-recipe sf-amd">

**AMD GPU · Linux x86-64 · ROCm 7**

Install [ROCm 7](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
for your GPU first. The commands below install the matching JAX plugin.

<div class="sf-uv">

```shell
uv sync --locked --no-dev
uv pip install "jax[rocm7-local]==0.11.1"
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e . "jax[rocm7-local]==0.11.1"
```

</div>

</div>

<div class="sf-recipe sf-tpu">

**Google TPU · Linux x86-64**

Run on a [Cloud TPU VM](https://docs.jax.dev/en/latest/installation.html#google-cloud-tpu)
with glibc 2.31 or later. Check [double precision on TPU](concepts/sparse-power-flow.md#hardware-and-precision)
before running AC power flow.

<div class="sf-uv">

```shell
uv sync --locked --no-dev --extra tpu
```

</div>

<div class="sf-pip">

```shell
python -m pip install -e ".[tpu]"
```

</div>

</div>

</div>

## Verify the installation

With uv, activate the new environment or prefix the following commands with
`uv run --no-sync`. Check that JAX lists the device you selected. If you see only `CpuDevice`
on an accelerator host, check the [JAX platform requirements](https://docs.jax.dev/en/latest/installation.html)
before running a benchmark.

```shell
python -c "import jax, pymetis; print(jax.devices())"
```

All options above include PyMetis for [sparse transmission ordering](reference/networks.md).
On Windows or Linux ARM64 without a compiler, `uv sync --locked --no-dev` gives a
CPU installation with greedy ordering. With pip, use `python -m pip install -e .`. Omit `, pymetis` from the check in that case.

If your instructions include `uv pip install`, repeat those commands after
`uv sync` to restore the selected packages.

## Available networks

The standard installation provides [46 distribution networks](tutorials/5_standalone_power_flow.ipynb),
including IEEE13, IEEE123, IEEE8500 and EULV. To list their names, run

```shell
python -c "from sageflex.networks import DistributionNetwork; print(DistributionNetwork.available_networks())"
```

For the [IEEE8500 reference case](reference/networks.md#ieee8500), set
`feeder_base_load_scale=0.2` to match the load at which the regulator taps
and capacitors were fixed.

SAGEflex installs **pandapower** and **PYPOWER** by default. You can
load transmission cases such as `case14`, `case30`, `case118` and `case300`,
or [import a balanced AC network from pandapower](how-to/solve-power-flow.md#use-another-feeder-or-a-pandapower-network).

## Command line and tracking

```shell
sageflex --help
```

For optional W&B tracking, add `--extra tracking` to your selected
`uv sync` command. Keep the platform options and rerun the full sequence.
With pip, add `tracking` to the extras, for example `python -m pip install -e ".[tracking]"`.

## Run a tutorial or start a project

Install JupyterLab in the same environment with `uv pip install jupyterlab`
or `python -m pip install jupyterlab`.
[Download a notebook](tutorials/index.md) or get the complete notebook ZIP.
Use the kernel where you installed SAGEflex. For a blank project or one
with the two charging sites, run one of the following commands.

```shell
sageflex init my-project
sageflex init my-ev-study --demo ev_charging
```

When using uv from the checkout, prefix these commands with `uv run --no-sync`.
If you installed a wheel before the demo archives were published, set
`SAGEFLEX_RESOURCES` to the local archive directory to use `--demo` or `--demos`.
See the [CLI reference](reference/cli.md#research-projects) for details on
the demonstration projects and offline archives.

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
