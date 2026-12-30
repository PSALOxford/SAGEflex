# Installation

Use Python 3.12 or newer. The commands below install SAGEflex directly from
GitHub at the same commit as the [Colab tutorials](tutorials/index.md).

## Choose a backend

Choose your compute device, operating system and CPU architecture.
With [uv](https://docs.astral.sh/uv/getting-started/installation/), create
a virtual environment with `uv venv --python 3.12`. With pip, activate
a fresh virtual environment before running the commands.

<div class="sf-install">

<div class="sf-recipe sf-cpu">

**CPU · Linux x86-64**

<div class="sf-uv">

```shell
uv pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

</div>

<div class="sf-recipe sf-mac">

**CPU · macOS on Apple silicon**

The prebuilt `sparsax` package requires macOS 15 or later.

<div class="sf-uv">

```shell
uv pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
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
uv pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" `
  --config-settings-package pymetis:setup-args=--vsenv `
  --config-settings-package 'pymetis:setup-args=-Dc_args=/DWIN32 /DUSE_GKREGEX /FImath.h /D__thread=__declspec(thread)'
```

</div>

<div class="sf-pip">

```powershell
python -m pip install "pymetis>=2025.2.2" `
  --config-settings=setup-args=--vsenv `
  --config-settings='setup-args=-Dc_args=/DWIN32 /DUSE_GKREGEX /FImath.h /D__thread=__declspec(thread)'
python -m pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

</div>

<div class="sf-recipe sf-arm">

**CPU · Linux ARM64**

Install C and C++ compilers to build PyMetis from source.

<div class="sf-uv">

```shell
uv pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

</div>

<div class="sf-recipe sf-cuda12">

**NVIDIA GPU · Linux x86-64 · CUDA 12**

<div class="sf-uv">

```shell
uv pip install "sageflex[cuda12] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[cuda12] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

</div>

<div class="sf-recipe sf-cuda12-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 12**

Install C and C++ compilers for PyMetis.

<div class="sf-uv">

```shell
uv pip install "sageflex[metis,cuda12] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[metis,cuda12] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

</div>

<div class="sf-recipe sf-cuda13">

**NVIDIA GPU · Linux x86-64 · CUDA 13**

<div class="sf-uv">

```shell
uv pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[cuda13]==0.11.1"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[cuda13]==0.11.1"
```

</div>

</div>

<div class="sf-recipe sf-cuda13-arm">

**NVIDIA GPU · Linux ARM64 · CUDA 13**

Load C and C++ compilers for PyMetis on ARM64 hosts such as NVIDIA GH200.

<div class="sf-uv">

```shell
uv pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[cuda13]==0.11.1"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[cuda13]==0.11.1"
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
uv pip install "sageflex[cuda13-spineax] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[cuda13-spineax] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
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
Build SpineAX 0.0.5 from source with cuDSS 0.8.0.10. It links to
`libcudss.so.0`. The cuDSS 1.0 package supplies `libcudss.so.1`.

<div class="sf-uv">

```shell
uv pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[cuda13]==0.11.1" "nvidia-cudss-cu13==0.8.0.10" nvidia-cusparse
uv pip install "cmake>=3.26" ninja scikit-build-core nanobind
uv pip install --no-build-isolation \
  "spineax @ git+https://github.com/johnviljoen/spineax.git@v0.0.5"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[metis] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[cuda13]==0.11.1" "nvidia-cudss-cu13==0.8.0.10" nvidia-cusparse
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
uv pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[rocm7-local]==0.11.1"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip" "jax[rocm7-local]==0.11.1"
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
uv pip install "sageflex[tpu] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

<div class="sf-pip">

```shell
python -m pip install "sageflex[tpu] @ https://github.com/PSALOxford/SAGEflex/archive/0a4811e2331272d336232af8a621ae34b86a32c3.zip"
```

</div>

</div>

</div>

## Verify the installation

The 1.0 candidate has run on Windows x86-64 CPU, Linux x86-64 CPU and
NVIDIA GPUs, and Linux ARM64 with GH200. On GH200 the training runs used
CUDA 12. A separate CUDA 13 installation ran both the JAX-native and cuDSS
power flow solvers. The Apple silicon, AMD ROCm and Google TPU commands
are installation options awaiting a hardware check on this candidate.

With uv, activate the new environment or prefix the following commands with
`uv run --no-sync`. Check that JAX lists the device you selected. If you see only `CpuDevice`
on an accelerator host, check the [JAX platform requirements](https://docs.jax.dev/en/latest/installation.html)
before running a benchmark.

```shell
python -c "import jax, pymetis; print(jax.devices())"
```

All options above include PyMetis for [sparse transmission ordering](reference/networks.md).
On Windows or Linux ARM64 without a compiler, omit the `metis` extra and
PyMetis build options to use the CPU solver with greedy ordering. In that case,
replace `sageflex[metis]` with `sageflex` and omit `, pymetis` from the check above.

### Windows paths with pip

If pip reports `WinError 206` or a missing file inside `orbax/checkpoint`,
use the uv recipe in a fresh environment. On Windows with long paths disabled,
even a short environment name can exceed the path limit for Orbax test files.
To stay with pip, activate a fresh virtual environment and run this PowerShell
command before installing SAGEflex. It sets an extended path for
Orbax alone. The SAGEflex installation resolves the dependencies.

```powershell
python -m pip install --no-deps --prefix "\\?\$env:VIRTUAL_ENV" "orbax-checkpoint==0.12.13"
```

After installing SAGEflex, run `python -m pip check`.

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

For W&B tracking, add `tracking` to the extras before `@` in the install command.
For example, use `sageflex[tracking]` or `sageflex[cuda12,tracking]`.

## Run a tutorial or start a project

Install JupyterLab in the same environment with `uv pip install jupyterlab`
or `python -m pip install jupyterlab`.
[Download a notebook](tutorials/index.md) or get the complete notebook ZIP.
Use the kernel where you installed SAGEflex. The blank project and
standalone notebooks need no demo archive. To create a blank project, run

```shell
sageflex init my-project
```

With an inactive uv environment, prefix commands with `uv run --no-sync`.

To create a project with two charging sites, run

```shell
sageflex init my-ev-study --demo ev_charging
```

See the [CLI reference](reference/cli.md#research-projects) for the
available demonstration projects.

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
