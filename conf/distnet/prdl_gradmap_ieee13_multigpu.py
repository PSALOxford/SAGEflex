"""Experimental environment-axis placement on two same-model local GPUs."""

from dataclasses import replace

from prdl_gradmap_ieee13 import config as base_config


config = {
    **base_config,
    # Global batch: each selected GPU receives 250 of these 500 episodes.
    "num_parallel_envs": 500,
    # None keeps single-device execution; (0, 1) selects two local GPUs.
    # Indices follow jax.local_devices() after CUDA_VISIBLE_DEVICES filtering.
    # Use same-model GPUs on one host. Real multi-GPU scaling is not yet measured.
    "training_device_ids": (0, 1),
    "environment_options": {
        **base_config["environment_options"],
        "environment_parameters": replace(
            base_config["environment_options"]["environment_parameters"],
            # explicit_zbus / implicit_zbus; cuDSS requires sparse Y.
            distribution_power_flow="implicit_zbus",
            # native_gmres / native_bicgstab / sparsax_klu / spineax_cudss.
            # cuDSS needs the cuda13-spineax extra and device-local factors.
            distribution_linear_solver="spineax_cudss",
            # implicit_zbus supports only the implicit derivative.
            distribution_derivative="implicit",
        ),
    },
    # True rematerializes physical replay to trade compute for gradient memory.
    "checkpoint_environment_step": False,
    "run_name": "prdl_gradmap_ieee13_two_gpus",
}
