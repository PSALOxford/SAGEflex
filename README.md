# SAGEflex

SAGEflex is a multi-agent reinforcement learning project built on top of JaxMARL, focusing on the coordination of grid-edge flexibility across system scales.

## Prerequisites

- Docker and Docker Compose
- NVIDIA Docker runtime (for GPU support)
- Git

## Installation Options

### Option 1: Docker (Recommended)

The easiest way to run SAGEflex is using Docker with GPU support.

#### Build and Run with Docker Compose

1. Clone the repository:
```bash
git clone <repository-url>
cd SAGEflex
```

2. Build and run the container:
```bash
docker-compose run --rm sageflex-gpu python powerflow/ieee13_powerflow.py
```

This command will:
- Build the Docker image (if not already built)
- Run the container with GPU support
- Execute the power flow test script
- Remove the container after execution

#### Manual Docker Commands

Alternatively, you can build and run manually:

```bash
# Build the image
docker-compose build sageflex-gpu

# Run interactively
docker-compose run --rm sageflex-gpu bash

# Run specific scripts
docker-compose run --rm sageflex-gpu python <script-name>
```

### Option 2: Local Installation

If you prefer to install locally, create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate sageflex
```

## Testing installation

3. Test the installation:
```bash
python powerflow/test_jax_powerflow.py
```

## Testing the Installation

To verify everything is working correctly, run the power flow test:

```bash
docker-compose run --rm sageflex-gpu python powerflow/ieee13_powerflow_jax.py
```

This test script validates the IEEE 13-bus power flow analysis functionality.

To check that CUDA is working correctly, you can run:

```bash
docker-compose run --rm sageflex-gpu python -c "import jax; print(jax.devices())"
```

You should see a list of available devices, including any GPUs detected by JAX, e.g., `[gpu(id=0)]`.

### Locally

1. Activate the conda environment if not already activated
```bash
conda activate sageflex
```
1. Run a sample training
```bash
python algorithms/hems_c/train_ippo_c.py WANDB_MODE=offline
```

This should output a training progress PNG image on completion.

> [!NOTE]
> This disables [Weights & Biases](https://wandb.ai) syncing to the online
> cloud instance. You can setup an online account to get interactive
> visualisation of training progress; in that case, override the `WANDB_*`
> configuration values in
> [ippo_ff_hems_c.yaml](algorithms/hems_c/ippo_ff_hems_c.yaml), eit
> on the command line (as above) or change the configuration in your local copy.

## Project Structure

- `powerflow/` - Power flow analysis modules
- `JaxMARL/` - Multi-agent reinforcement learning framework
- `config/` - Configuration files for different algorithms
- `outputs/` - Training outputs and results
- `requirements.txt` - Python dependencies
- `environment.yml` - Conda environment specification
- `docker-compose.yml` - Docker Compose configuration

## Usage

### Running Power Flow Analysis

```bash
# IEEE 13-bus power flow
docker-compose run --rm sageflex-gpu python powerflow/ieee13_powerflow.py

# JAX-based power flow
docker-compose run --rm sageflex-gpu python powerflow/ieee13_powerflow_jax.py
```

### Development

For development work, you can mount the workspace and run interactively:

```bash
docker-compose run --rm sageflex-gpu bash
```

This will give you a shell inside the container with the project directory mounted at `/workspace`.

## Docker Configuration

The project uses NVIDIA's JAX Docker image as the base, which includes:
- CUDA support
- JAX framework
- Python 3.x
- Common scientific computing libraries

Additional dependencies are installed via `requirements.txt`.

## GPU Support

The Docker configuration is set up to use NVIDIA GPUs automatically. Ensure you have:
- NVIDIA drivers installed
- NVIDIA Docker runtime configured
- Docker Compose with GPU support

