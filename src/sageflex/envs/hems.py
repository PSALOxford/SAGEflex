"""Grouped-agent HEMS environment.

HEMS is a **sibling** of the distribution and coupled environments, not a
specialisation of either. All three inherit the readable RL formulation from
:class:`~sageflex.envs.grid_env.GridEnv` and define their own network model.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
import numpy as np

from ..data.providers import BaseEpisodeProvider
from .differentiability import hems_differentiability_signature
from .grid_env import GridEnv, State
from .logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
    NetworkStateUpdate,
)
from .networks.api import (
    NetworkBackend,
    NetworkStep,
    require_normal_float32,
    require_non_negative_float,
    require_positive_float,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


__all__ = ("HEMS", "EnvParams", "State")


@struct.dataclass
class EnvParams:
    """Simple-network knobs most users tweak for HEMS experiments."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = 1.0
    substation_cap: float = 10.0
    substation_cap_reverse: float = 8.0
    solver_failure_penalty: float = 1.0


class HEMS(GridEnv):
    """Grouped-agent HEMS with simple aggregate network constraints.

    ``GridEnv`` exposes the shared state, actions, observation, costs,
    constraints, rewards, and transition. This class defines HEMS physics.

    Most users only need to touch:
    - ``agent_configs`` to decide which devices each home owns
    - ``env_params.substation_cap`` and ``substation_cap_reverse``
    - ``mode`` to choose the provider's train or test split
    """

    def _resolve_env_params(
        self,
        env_params: EnvParams,
        network_name: str,
    ) -> EnvParams:
        """Resolve device scaling before the typed device batches are built."""
        del network_name
        env_params = self._validate_grid_params(env_params)
        capacity_scaler = (
            1.0
            if env_params.capacity_scaler is None
            else require_positive_float(
                env_params.capacity_scaler,
                "capacity_scaler",
            )
        )
        return env_params.replace(capacity_scaler=capacity_scaler)

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "hems",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
        network_backend: NetworkBackend | None = None,
    ):
        """Build the grouped-agent HEMS variant."""
        super().__init__(
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            mode=mode,
            network_seed=network_seed,
            network_name=network_name,
            env_params=env_params,
            action_type=action_type,
            action_nbins=action_nbins,
            episode_provider=episode_provider,
            env_logic=env_logic,
            network_backend=network_backend,
        )
        self.differentiability_signature = hems_differentiability_signature(
            self,
            expected_environment_type=HEMS,
        )

    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: EnvParams,
        network_backend: NetworkBackend | None,
    ) -> None:
        """Build the copper plate and its two explicit global constraints."""
        from .networks.copper_plate import CopperPlateBackend

        del network_name, network_seed, hours, dt
        self.global_constraint_names = ["substation", "network_failure"]
        self.global_constraint_original_names = {
            "substation": "substation_kW",
            "network_failure": "network_failure_flag",
        }
        substation_cap = require_non_negative_float(
            env_params.substation_cap,
            "substation_cap",
        )
        substation_reverse_cap = require_non_negative_float(
            env_params.substation_cap_reverse,
            "substation_cap_reverse",
        )
        if network_backend is None:
            network_backend = CopperPlateBackend.create(
                num_meters=self.num_agents,
                substation_cap_kW=(
                    substation_cap * env_params.capacity_scaler
                ),
                substation_reverse_cap_kW=(
                    substation_reverse_cap * env_params.capacity_scaler
                ),
            )
        self.set_network_backend(network_backend)
        required_capacities = ("substation_cap_kW", "substation_reverse_cap_kW")
        if any(not hasattr(network_backend, name) for name in required_capacities):
            raise TypeError(
                "HEMS default logic requires a backend with finite "
                "substation_cap_kW and substation_reverse_cap_kW values."
            )
        cap_scale = max(
            network_backend.substation_cap_kW,
            network_backend.substation_reverse_cap_kW,
            1.0e-6,
        )
        normalisation = require_normal_float32(
            cap_scale * self.episode_length,
            "HEMS substation constraint normalisation",
        )
        self.substation_constraint_normalisation = jnp.asarray(
            normalisation,
            dtype=jnp.float32,
        )
        margin_bound = _float32_reduction_bound(
            np.asarray(
                [
                    self.network_numeric_bounds.substation_p_abs_kW,
                    max(
                        network_backend.substation_cap_kW,
                        network_backend.substation_reverse_cap_kW,
                    ),
                ],
                dtype=np.float32,
            ),
            "Maximum HEMS substation margin",
        )
        try:
            _float32_division_upper_bound(
                float(margin_bound),
                float(normalisation),
                "Maximum normalised HEMS substation margin",
            )
        except ValueError as exc:
            raise ValueError(
                "Maximum normalised HEMS substation constraint must remain "
                "finite in float32."
            ) from exc

    def interpret_network_step(
        self,
        backend_step: NetworkStep,
    ) -> NetworkOutput:
        """Apply the HEMS capacity constraint to a copper-plate solve."""
        from .networks.copper_plate import CopperPlateMeasurements

        if not isinstance(backend_step.measurements, CopperPlateMeasurements):
            raise TypeError(
                "HEMS default logic requires CopperPlateMeasurements."
            )
        backend = self.network_backend
        substation_power = backend_step.substation_p_kW
        import_margin = substation_power - backend.substation_cap_kW
        export_margin = -substation_power - backend.substation_reverse_cap_kW
        raw_violation = jax.nn.relu(import_margin) + jax.nn.relu(export_margin)
        raw_margin = jnp.where(
            raw_violation > 0.0,
            raw_violation,
            jnp.maximum(import_margin, export_margin),
        ).astype(jnp.float32)
        normalisation = self.substation_constraint_normalisation
        converged = backend_step.status.converged
        failure_violation, failure_margin = self._solver_failure_constraint(
            converged
        )
        dtype = jnp.float32
        v_const = jnp.asarray(1.0, dtype=dtype)
        return NetworkOutput(
            backend_step=backend_step,
            state_update=NetworkStateUpdate(
                substation_power=jnp.asarray(substation_power, dtype=dtype),
                v_min_A=v_const,
                v_max_A=v_const,
                v_min_B=v_const,
                v_max_B=v_const,
                v_min_C=v_const,
                v_max_C=v_const,
                max_line_loading=jnp.asarray(
                    jnp.abs(substation_power), dtype=dtype
                ),
            ),
            voltage_observation=jnp.ones((self.num_devices,), dtype=dtype),
            normalised_constraints={
                "substation": jnp.asarray(
                    raw_violation / normalisation, dtype=dtype
                ),
                "network_failure": failure_violation,
            },
            raw_constraints={
                "substation_kW": jnp.asarray(raw_violation, dtype=dtype),
                "network_failure_flag": failure_violation,
            },
            normalised_constraint_margins={
                "substation": jnp.asarray(
                    raw_margin / normalisation, dtype=dtype
                ),
                "network_failure": failure_margin,
            },
            raw_constraint_margins={
                "substation_kW": jnp.asarray(raw_margin, dtype=dtype),
                "network_failure_flag": failure_margin,
            },
            constraint_applicability={
                "substation": converged,
                "network_failure": jnp.asarray(True, dtype=jnp.bool_),
            },
            telemetry={},
        )
