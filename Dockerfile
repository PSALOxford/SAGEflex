FROM nvcr.io/nvidia/jax:23.08-py3

# Basic tools
RUN apt-get update && apt-get install -y --no-install-recommends \
	ca-certificates \
	&& rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Upgrade pip and setuptools
RUN python3 -m pip install --upgrade pip setuptools wheel

# Install CUDA-enabled JAX compatible with CUDA 12.1 in this base image.
# 0.4.11 has published CUDA12 + cuDNN 8.8 wheels and satisfies JaxMARL (<=0.4.38).
RUN python3 -m pip install \
	"jax==0.4.11" \
	"jaxlib==0.4.11+cuda12.cudnn88" \
	-f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# Ensure cuDNN 8.8 is available to satisfy jaxlib 0.4.11+cuda12.cudnn88
RUN python3 -m pip install "nvidia-cudnn-cu12<8.9,>=8.8"

# Let JAX auto-select available backend; avoid forcing flags that may conflict with base image settings
ENV XLA_FLAGS=
ENV JAX_PLATFORMS=

# Project requirements after JAX to avoid unwanted jaxlib downgrades
COPY ./requirements.txt ./requirements.txt
RUN python3 -m pip install -r requirements.txt

# # Copy JaxMARL library and install it as an editable package
# COPY ./JaxMARL ./JaxMARL
# RUN pip install -e ./JaxMARL