# Docker Setup for SAGEflex

This Docker setup provides both GPU-enabled and CPU-only containerized environments for running JAX-based power flow calculations.

## Prerequisites

### For GPU Support (Optional)
1. **NVIDIA Docker Runtime**: Install nvidia-docker2 on your host system
   ```bash
   # Ubuntu/Debian
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-docker2
   sudo systemctl restart docker
   ```

2. **NVIDIA Drivers**: Ensure NVIDIA drivers are installed on the host system
   ```bash
   nvidia-smi  # Should show GPU information
   ```

### For CPU-Only Mode
- Only Docker is required (no NVIDIA dependencies needed)

## Quick Start

### Option 1: Using Docker Compose Directly (Recommended)

**CPU-Only Mode (Always Works):**
```bash
# Run CPU-only container
docker-compose run --rm sageflex-cpu

# Run specific Python script
docker-compose run --rm sageflex-cpu python powerflow/ieee13_powerflow_jax.py

# Start Jupyter notebook
docker-compose run --rm -p 8888:8888 sageflex-cpu jupyter notebook --ip=0.0.0.0 --allow-root

# Test JAX installation
docker-compose run --rm sageflex-cpu python -c "import jax; print('JAX devices:', jax.devices())"
```

**GPU Mode (Requires nvidia-docker):**
```bash
# Run GPU-enabled container (if nvidia-docker is available)
docker-compose run --rm sageflex-gpu

# Test GPU access
docker-compose run --rm sageflex-gpu python -c "import jax; print('JAX devices:', jax.devices())"
```

### Option 2: Using the Helper Script

```bash
# Auto-detect GPU/CPU and run interactively
./run.sh --auto

# Force CPU-only mode
./run.sh --cpu

# Force GPU mode (requires nvidia-docker)
./run.sh --gpu

# Run Jupyter notebook (auto-detect GPU/CPU)
./run.sh --auto jupyter

# Run specific Python file
./run.sh --auto python powerflow/ieee13_powerflow_jax.py

# Build and run
./run.sh --auto --build
```

## Verify CUDA Support

Once inside the container, verify that JAX can access the GPU:

```python
import jax
print("Available devices:", jax.devices())
print("JAX version:", jax.__version__)

# Test simple computation
import jax.numpy as jnp
x = jnp.array([1, 2, 3])
print("Test array:", x)
print("Device:", x.device())
```

## Development Workflow

1. **Interactive Development**:
   ```bash
   docker-compose run --rm sageflex bash
   ```

2. **Run Specific Scripts**:
   ```bash
   docker-compose run --rm sageflex python powerflow/ieee13_powerflow_jax.py
   ```

3. **Jupyter Notebooks**:
   ```bash
   docker-compose run --rm -p 8888:8888 sageflex jupyter notebook --ip=0.0.0.0 --allow-root
   ```

## Troubleshooting

### CUDA Issues
- Ensure nvidia-docker2 is installed and Docker daemon is restarted
- Check that `nvidia-smi` works on the host system
- Verify GPU is accessible with `docker run --gpus all nvidia/cuda:12.2-base nvidia-smi`

### Permission Issues
- The container runs as root by default
- Mount volumes with appropriate permissions: `-v $(pwd):/workspace:Z` (SELinux systems)

### Memory Issues
- Increase Docker memory limit in Docker Desktop settings
- Use `--shm-size=2g` flag for larger shared memory if needed

## Environment Variables

- `CUDA_HOME`: Path to CUDA installation
- `NVIDIA_VISIBLE_DEVICES`: Control which GPUs are visible (default: all)
- `NVIDIA_DRIVER_CAPABILITIES`: Driver capabilities (default: compute,utility)

## Notes

- The environment is based on the `environment.yml` file
- JAX with CUDA 12 support is pre-installed
- All dependencies from the conda environment are available
- The workspace is mounted as a volume for persistent development
