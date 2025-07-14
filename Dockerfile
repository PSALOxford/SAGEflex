# Use NVIDIA JAX container with CUDA support pre-installed
FROM nvcr.io/nvidia/jax:23.08-py3

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Install additional system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    ca-certificates \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda (if not already present)
RUN if [ ! -d "/opt/conda" ]; then \
    wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p /opt/conda && \
    rm ~/miniconda.sh; \
    fi

# Add conda to path if not already there
ENV PATH /opt/conda/bin:$PATH

# Set working directory
WORKDIR /workspace

# Copy environment file first for better caching
COPY environment.yml .

# Install additional packages from environment.yml
# Note: JAX with CUDA is already installed in the base image
RUN pip install \
    pandas \
    numpy \
    scipy \
    scikit-learn \
    matplotlib \
    seaborn \
    cvxpy \
    pyomo \
    joblib \
    jupyter \
    gymnasium \
    'stable-baselines3[extra]' \
    optuna

# Verify JAX CUDA installation
RUN python -c "import jax; print('JAX devices:', jax.devices()); print('JAX version:', jax.__version__)"

# Copy the rest of the project
COPY . .

# Set the default command to start bash
CMD ["/bin/bash"]
