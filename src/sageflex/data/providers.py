from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import jax.numpy as jnp
import jax
import chex
import pandas as pd

from .episode_utils import (
    find_common_contiguous_blocks,
    normalize_time_index as normalize_time_index_fn,
    resolve_time_axis_type_and_cadence as resolve_time_axis_type_and_cadence_fn,
)
from .validation.validator import (
    load_and_preprocess_dataset,
)


EpisodeBatch: TypeAlias = dict[str, chex.Array]


class BaseEpisodeProvider:
    """Base class for episode providers."""

    def __init__(self):
        self.split = "train"
        self._active_epoch = 0

    def __iter__(self):
        return self

    def __next__(self) -> EpisodeBatch:
        if not hasattr(self, "episodes_per_batch"):
            raise AttributeError(
                "episodes_per_batch must be defined by provider subclasses."
            )
        split = self.split
        block_order = self._split_orders[split]
        block_ptr = self._split_ptrs[split]
        batch_size = int(self.episodes_per_batch)

        if batch_size > len(block_order):
            if not hasattr(self, "rng"):
                raise AttributeError("rng must be defined by provider subclasses.")
            if len(block_order) == 0:
                raise StopIteration
            sampled_block_ids = np.asarray(
                self.rng.choice(block_order, size=batch_size, replace=True),
                dtype=np.int32,
            )
            return self._build_batch_from_block_ids(sampled_block_ids)

        accumulated_data: dict[str, list[np.ndarray]] = {}

        while True:
            if len(accumulated_data) > 0:
                first_signal = next(iter(accumulated_data.keys()))
                if len(accumulated_data[first_signal]) >= int(self.episodes_per_batch):
                    break

            if block_ptr >= len(block_order):
                raise StopIteration

            block_id = int(block_order[block_ptr])
            block_ptr += 1
            episode = self.read_episode_by_block_id(block_id)
            for signal_name, time_slice in episode.items():
                if signal_name not in accumulated_data:
                    accumulated_data[signal_name] = []
                accumulated_data[signal_name].append(time_slice)

        batch: EpisodeBatch = {}
        for signal_name, episodes_list in accumulated_data.items():
            stacked = np.stack(episodes_list, axis=0)
            if stacked.ndim == 3:
                transposed = np.transpose(stacked, (0, 2, 1))
                contiguous_numpy = np.ascontiguousarray(transposed, dtype=np.float32)
            elif stacked.ndim == 2:
                contiguous_numpy = np.ascontiguousarray(stacked, dtype=np.float32)
            else:
                raise ValueError(
                    f"Unsupported episode tensor rank for [{signal_name}]: {stacked.ndim}"
                )
            batch[signal_name] = jax.device_put(jnp.asarray(contiguous_numpy))

        self._split_ptrs[split] = block_ptr
        return batch

    def _build_batch_from_block_ids(self, block_ids: np.ndarray) -> EpisodeBatch:
        accumulated_data: dict[str, list[np.ndarray]] = {}
        for block_id in block_ids:
            episode = self.read_episode_by_block_id(int(block_id))
            for signal_name, time_slice in episode.items():
                if signal_name not in accumulated_data:
                    accumulated_data[signal_name] = []
                accumulated_data[signal_name].append(time_slice)

        batch: EpisodeBatch = {}
        for signal_name, episodes_list in accumulated_data.items():
            stacked = np.stack(episodes_list, axis=0)
            if stacked.ndim == 3:
                transposed = np.transpose(stacked, (0, 2, 1))
                contiguous_numpy = np.ascontiguousarray(transposed, dtype=np.float32)
            elif stacked.ndim == 2:
                contiguous_numpy = np.ascontiguousarray(stacked, dtype=np.float32)
            else:
                raise ValueError(
                    f"Unsupported episode tensor rank for [{signal_name}]: {stacked.ndim}"
                )
            batch[signal_name] = jax.device_put(jnp.asarray(contiguous_numpy))
        return batch

    def read_episode_by_block_id(self, block_id: int) -> dict[str, np.ndarray]:
        """Read one fixed-length episode window for a given block id.

        Returns per-signal numpy arrays with no batch axis, using one shape contract:
        - all signals: (T, D) float32
        - scalar signals must be broadcast across D in the concrete provider.
        """
        raise NotImplementedError(
            "Subclasses must implement read_episode_by_block_id(block_id)."
        )

    def build_normalization_stats_from_episode_reader(
        self,
    ) -> dict[str, dict[str, chex.Array]]:
        """Compute per-split normalization stats via read_episode_by_block_id."""
        if not hasattr(self, "num_devices"):
            raise AttributeError("num_devices must be defined by provider subclasses.")

        num_devices = int(self.num_devices)
        stats_by_split: dict[str, dict[str, chex.Array]] = {}
        for split in ("train", "test", "validation"):
            block_ids = self._split_epoch_blocks[split]
            if block_ids.size == 0:
                stats_by_split[split] = {
                    "import_price_min": jnp.zeros((num_devices,), dtype=jnp.float32),
                    "import_price_max": jnp.ones((num_devices,), dtype=jnp.float32),
                    "export_price_min": jnp.zeros((num_devices,), dtype=jnp.float32),
                    "export_price_max": jnp.ones((num_devices,), dtype=jnp.float32),
                    "net_demand_min": jnp.zeros((num_devices,), dtype=jnp.float32),
                    "net_demand_max": jnp.ones((num_devices,), dtype=jnp.float32),
                    "outdoor_temp_min": jnp.zeros((num_devices,), dtype=jnp.float32),
                    "outdoor_temp_max": jnp.ones((num_devices,), dtype=jnp.float32),
                }
                continue

            imp_min = np.full((num_devices,), np.inf, dtype=np.float32)
            imp_max = np.full((num_devices,), -np.inf, dtype=np.float32)
            exp_min = np.full((num_devices,), np.inf, dtype=np.float32)
            exp_max = np.full((num_devices,), -np.inf, dtype=np.float32)
            net_min = np.full((num_devices,), np.inf, dtype=np.float32)
            net_max = np.full((num_devices,), -np.inf, dtype=np.float32)
            temp_min = np.full((num_devices,), np.inf, dtype=np.float32)
            temp_max = np.full((num_devices,), -np.inf, dtype=np.float32)

            for block_id in block_ids:
                episode = self.read_episode_by_block_id(int(block_id))
                imp_raw = np.asarray(episode["import_price"], dtype=np.float32)
                exp_raw = np.asarray(episode["export_price"], dtype=np.float32)
                dem_raw = np.asarray(episode["demand"], dtype=np.float32)
                sol_raw = np.asarray(episode["solar"], dtype=np.float32)
                tmp_raw = np.asarray(episode["temperature"], dtype=np.float32)

                imp = imp_raw.T
                exp = exp_raw.T
                dem = dem_raw.T
                sol = sol_raw.T
                net = dem - sol

                if imp.shape[0] != num_devices:
                    raise ValueError(
                        f"import_price device axis mismatch in normalization stats: "
                        f"expected {num_devices}, got {imp.shape[0]}."
                    )
                if exp.shape[0] != num_devices:
                    raise ValueError(
                        f"export_price device axis mismatch in normalization stats: "
                        f"expected {num_devices}, got {exp.shape[0]}."
                    )
                if dem.shape[0] != num_devices:
                    raise ValueError(
                        f"demand device axis mismatch in normalization stats: "
                        f"expected {num_devices}, got {dem.shape[0]}."
                    )
                if sol.shape[0] != num_devices:
                    raise ValueError(
                        f"solar device axis mismatch in normalization stats: "
                        f"expected {num_devices}, got {sol.shape[0]}."
                    )

                if tmp_raw.ndim == 1:
                    tmp = np.tile(tmp_raw[None, :], (num_devices, 1))
                elif tmp_raw.ndim == 2 and tmp_raw.shape[1] == 1:
                    tmp = np.tile(tmp_raw.T, (num_devices, 1))
                else:
                    tmp = tmp_raw.T

                if tmp.shape[0] != num_devices:
                    raise ValueError(
                        f"temperature device axis mismatch in normalization stats: "
                        f"expected {num_devices}, got {tmp.shape[0]}."
                    )

                imp_min = np.minimum(imp_min, imp.min(axis=1))
                imp_max = np.maximum(imp_max, imp.max(axis=1))
                exp_min = np.minimum(exp_min, exp.min(axis=1))
                exp_max = np.maximum(exp_max, exp.max(axis=1))
                net_min = np.minimum(net_min, net.min(axis=1))
                net_max = np.maximum(net_max, net.max(axis=1))
                temp_min = np.minimum(temp_min, tmp.min(axis=1))
                temp_max = np.maximum(temp_max, tmp.max(axis=1))

            stats_by_split[split] = {
                "import_price_min": jnp.asarray(imp_min, dtype=jnp.float32),
                "import_price_max": jnp.asarray(imp_max, dtype=jnp.float32),
                "export_price_min": jnp.asarray(exp_min, dtype=jnp.float32),
                "export_price_max": jnp.asarray(exp_max, dtype=jnp.float32),
                "net_demand_min": jnp.asarray(net_min, dtype=jnp.float32),
                "net_demand_max": jnp.asarray(net_max, dtype=jnp.float32),
                "outdoor_temp_min": jnp.asarray(temp_min, dtype=jnp.float32),
                "outdoor_temp_max": jnp.asarray(temp_max, dtype=jnp.float32),
            }
        return stats_by_split

    @staticmethod
    def _normalize_split_name(split: str) -> str:
        split_normalized = str(split).strip().lower()
        if split_normalized == "eval":
            split_normalized = "validation"
        if split_normalized not in {"train", "test", "validation"}:
            raise ValueError(
                f"Unsupported split {split!r}. Expected one of: train, test, validation."
            )
        return split_normalized

    def get_split_episode_count(self, split: str = "train") -> int:
        if not hasattr(self, "_split_epoch_blocks"):
            raise AttributeError(
                "Episode split state has not been configured yet."
            )
        normalized_split = self._normalize_split_name(split)
        return int(self._split_epoch_blocks[normalized_split].size)

    def set_split(self, split: str) -> None:
        self.split = self._normalize_split_name(split)

    @staticmethod
    def build_fixed_length_episode_blocks(
        contiguous_blocks: list[tuple[int, int]], episode_length: int
    ) -> list[tuple[int, int]]:
        """Split each contiguous range into non-overlapping fixed-length windows."""
        windows: list[tuple[int, int]] = []
        ep_len = int(episode_length)
        for start_pos, end_pos in contiguous_blocks:
            block_len = int(end_pos - start_pos)
            n_windows = block_len // ep_len
            for w in range(n_windows):
                w_start = int(start_pos + w * ep_len)
                windows.append((w_start, w_start + ep_len))
        return windows

    @staticmethod
    def build_split_epoch_blocks(
        *,
        num_episode_blocks: int,
        test_prop: float,
        validation_prop: float,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        if test_prop < 0.0 or validation_prop < 0.0:
            raise ValueError("test_prop and validation_prop must be non-negative.")
        if test_prop + validation_prop >= 1.0:
            raise ValueError("test_prop + validation_prop must be < 1.0.")

        block_ids = np.arange(num_episode_blocks, dtype=np.int32)
        rng.shuffle(block_ids)
        n_total = int(block_ids.shape[0])
        n_test = int(np.floor(n_total * test_prop))
        n_val = int(np.floor(n_total * validation_prop))
        n_train = n_total - n_test - n_val
        if n_train <= 0:
            raise ValueError(
                "Split configuration leaves no train episodes. Adjust test/validation proportions."
            )

        train_ids = block_ids[:n_train]
        test_ids = block_ids[n_train : n_train + n_test]
        val_ids = block_ids[n_train + n_test :]
        return {
            "train": train_ids,
            "test": test_ids,
            "validation": val_ids,
        }

    def initialize_epoch_state(
        self, split_epoch_blocks: dict[str, np.ndarray]
    ) -> None:
        self._split_epoch_blocks = split_epoch_blocks
        self._split_orders = {
            split: np.array(blocks, dtype=np.int32)
            for split, blocks in self._split_epoch_blocks.items()
        }
        self._split_ptrs = {split: 0 for split in self._split_orders}

    def begin_epoch(self, *, rng: np.random.Generator) -> None:
        split = self.split
        order = np.array(self._split_epoch_blocks[split], dtype=np.int32)
        if order.size > 0:
            rng.shuffle(order)
        self._split_orders[split] = order
        self._split_ptrs[split] = 0
        self._active_epoch += 1

    def get_normalization_stats(self, split: str | None = None) -> dict[str, chex.Array]:
        raise NotImplementedError(
            "Subclasses must implement get_normalization_stats(split=...)."
        )

    def configure_splits(self, *, test_prop: float, validation_prop: float = 0.0) -> None:
        raise NotImplementedError(
            "Subclasses must implement configure_splits(test_prop=..., validation_prop=...)."
        )

    @staticmethod
    def resolve_time_axis_type_and_cadence(
        manifest: dict[str, Any],
    ) -> tuple[str, int | pd.Timedelta]:
        return resolve_time_axis_type_and_cadence_fn(manifest)

    @staticmethod
    def normalize_time_index(time_index: pd.Index, *, time_axis_type: str) -> pd.Index:
        return normalize_time_index_fn(time_index, time_axis_type=time_axis_type)

    @staticmethod
    def validate_num_devices_compatibility(
        *,
        expected_num_devices: int,
        configured_num_devices: int | None,
    ) -> None:
        if configured_num_devices is None:
            return
        if int(configured_num_devices) != int(expected_num_devices):
            raise ValueError(
                f"num_devices mismatch: expected {expected_num_devices}, got {configured_num_devices}"
            )

    @staticmethod
    def validate_episode_length_compatibility(
        *,
        expected_episode_length: int,
        configured_episode_length: int | None,
    ) -> None:
        if configured_episode_length is None:
            return
        if int(configured_episode_length) != int(expected_episode_length):
            raise ValueError(
                f"episode_length mismatch: expected {expected_episode_length}, got {configured_episode_length}"
            )


class InMemoryEpisodeProvider(BaseEpisodeProvider):
    """Episode provider that generates data in memory."""

    def __init__(
        self,
        data_path: Path,
        num_devices: int,
        episode_length: int,
        episodes_per_batch: int,
        test_prop: float = 0.2,
        validation_prop: float = 0.0,
        seed: int = 42,
    ):
        """Episode provider that generates data in memory.

        Args:
            data_path: Path to data directory containing manifest.json and timeseries files.
            num_devices: Number of devices (agents) in the environment.
            episode_length: Number of timesteps per episode.
            episodes_per_batch: Number of episodes per training batch.
            seed: Random seed for sampling reproducibility.
        """
        super().__init__()
        self.data_path = Path(data_path)
        self.num_devices = num_devices
        self.episode_length = episode_length
        self.episodes_per_batch = episodes_per_batch
        self.test_prop = float(test_prop)
        self.validation_prop = float(validation_prop)

        self._load_timeseries_data()
        self._validate_device_count()
        self.time_axis_type, self.cadence = self.resolve_time_axis_type_and_cadence(
            self.manifest
        )
        for signal_name, df in self.signal_data.items():
            normalized_idx = self.normalize_time_index(
                pd.Index(df.index), time_axis_type=self.time_axis_type
            )
            df.index = normalized_idx
            self.signal_data[signal_name] = df
        self.shared_index, contiguous_blocks = find_common_contiguous_blocks(
            time_cols=[df.index for df in self.signal_data.values()],
            cadence=self.cadence,
            min_episode_length=self.episode_length,
        )
        self.contiguous_blocks = contiguous_blocks
        self.episode_blocks = self.build_fixed_length_episode_blocks(
            self.contiguous_blocks, self.episode_length
        )
        self.num_episode_blocks = len(self.episode_blocks)
        if self.num_episode_blocks <= 0:
            raise ValueError(
                "No contiguous episode blocks found for the requested episode length."
            )

        self.rng = np.random.default_rng(seed)
        self.initialize_epoch_state(self._build_split_epoch_blocks())
        self._normalization_stats = self._build_normalization_stats()

    def configure_splits(self, *, test_prop: float, validation_prop: float = 0.0) -> None:
        self.test_prop = float(test_prop)
        self.validation_prop = float(validation_prop)
        self.initialize_epoch_state(self._build_split_epoch_blocks())
        self._normalization_stats = self._build_normalization_stats()

    def _load_timeseries_data(self):
        manifest, signal_dfs, report = load_and_preprocess_dataset(self.data_path)
        if manifest is None:
            raise ValueError("Failed to load manifest.json.")
        if not report.ok:
            raise ValueError(
                f"Dataset load/preprocessing failed with errors: {report.errors}"
            )
        self.manifest = manifest
        self.validation_report = report
        self.signal_data = signal_dfs

        for signal, df in self.signal_data.items():
            if "device_id" in df.columns:
                self.signal_data[signal] = _reshape_signal_with_device_axis(
                    name=signal,
                    df=df,
                    time_col="time",
                    device_col="device_id",
                )
                continue

            # Scalar signals (for example temperature) must keep only value column(s)
            # and use time as index, never treat time as a device axis.
            if "time" in df.columns:
                value_cols = [c for c in df.columns if c != "time"]
                if len(value_cols) != 1:
                    raise ValueError(
                        f"Scalar signal [{signal}] must have exactly one value column "
                        f"alongside [time], found {value_cols}."
                    )
                self.signal_data[signal] = df.set_index("time")[[value_cols[0]]]

    def _validate_device_count(self) -> None:
        """Require exact device-count match between dataset and provider config."""
        available: int | None = None
        for signal_name in ("import_price", "export_price", "demand", "solar"):
            df = self.signal_data.get(signal_name)
            if df is None:
                continue
            n_cols = int(df.shape[1])
            if available is None:
                available = n_cols
            elif n_cols != available:
                raise ValueError(
                    f"Inconsistent device axis across signals: "
                    f"expected {available}, got {n_cols} for [{signal_name}]."
                )

        if available is None:
            raise ValueError(
                "Unable to determine dataset device count from required device signals."
            )
        self.validate_num_devices_compatibility(
            expected_num_devices=available,
            configured_num_devices=int(self.num_devices),
        )

    def _build_split_epoch_blocks(self) -> dict[str, np.ndarray]:
        return self.build_split_epoch_blocks(
            num_episode_blocks=self.num_episode_blocks,
            test_prop=self.test_prop,
            validation_prop=self.validation_prop,
            rng=self.rng,
        )

    def _build_normalization_stats(self) -> dict[str, dict[str, chex.Array]]:
        return self.build_normalization_stats_from_episode_reader()

    def __iter__(self):
        self.begin_epoch(rng=self.rng)
        return self

    def read_episode_by_block_id(self, block_id: int) -> dict[str, np.ndarray]:
        start_pos, end_pos = self.episode_blocks[int(block_id)]
        target_timeline = self.shared_index[start_pos:end_pos]
        episode: dict[str, np.ndarray] = {}
        for signal_name, df in self.signal_data.items():
            time_slice = df.loc[target_timeline].to_numpy(dtype=np.float32)
            if signal_name == "temperature" and time_slice.ndim == 2 and time_slice.shape[1] == 1:
                time_slice = np.tile(time_slice, (1, int(self.num_devices)))
            episode[signal_name] = np.ascontiguousarray(time_slice, dtype=np.float32)
        return episode

    def get_normalization_stats(
        self, split: str | None = None
    ) -> dict[str, chex.Array]:
        selected_split = self._normalize_split_name(split or self.split)
        return self._normalization_stats[selected_split]


# class InMemoryEpisodeProvider(BaseEpisodeProvider):
#     """Episode provider that generates data in memory."""

#     def __init__(
#         self,
#         data_path: Path,
#         num_devices: int,
#         episode_length: int,
#         episodes_per_batch: int,
#         data_size: int,
#     ):
#         """Episode provider that generates data in memory.

#         Args:
#             data_path: Path to data directory containing manifest.json and timeseries files.
#             num_devices: Number of devices (agents) in the environment.
#             episode_length: Number of timesteps per episode.
#             episodes_per_batch: Number of episodes per training batch.
#             data_size: Total number of episodes available in the dataset.
#         """
#         self.data_path = data_path
#         self.num_devices = num_devices
#         self.episode_length = episode_length
#         self.episodes_per_batch = episodes_per_batch
#         self.data_size = data_size

#     #################################################
#     ############# SIMPLE ############################
#     #################################################

#     def generate_demand_profile_simple(
#         self,
#         import_price: jnp.ndarray,
#         solar_profile: jnp.ndarray,
#     ) -> jnp.ndarray:
#         # the output shape should be (Data, Agent, Time)
#         base_shape = import_price / import_price.max()  # shape (Data, Agent, Time)

#         demand_scaler = solar_profile.max(axis=[0, 2]) * 0.3
#         demand_profile = base_shape * demand_scaler[None, :, None]

#         profile_seed = int(getattr(self, "profile_seed", 42))
#         key = jax.random.PRNGKey(profile_seed + 202)

#         random_factors = jax.random.uniform(
#             key, shape=demand_profile.shape, minval=0.7, maxval=1.3
#         )
#         demand_profile = demand_profile * random_factors

#         return demand_profile

#     #################################################
#     ############## REAL #############################
#     #################################################

#     def generate_price_profile_real(self) -> tuple[jnp.ndarray, jnp.ndarray]:
#         # get the location of the current file
#         file_location = Path(
#             files("sageflex.data").joinpath("envs", "processed_reshaped_agile_data.npy")
#         )
#         arr = np.load(file_location)
#         import_price = arr[0]  # shape (N_day, 48)
#         export_price = arr[1]  # shape (N_day, 48)
#         # interpolate to match episode_length
#         import_price = self._interp_profile(import_price, axis=1)
#         export_price = self._interp_profile(export_price, axis=1)
#         # select the first self.data_size days
#         import_price = import_price[: self.data_size]
#         export_price = export_price[: self.data_size]

#         # for axis 1, we need to repeat it to the number of agents
#         # TODO: This seems highly inefficient. If the price is the same for all agents, we should just keep it as (Data, Time) and broadcast in the env.
#         # Is is possible that different agents have different prices? If so, this approach is fine, but we should consider generating different price profiles for each agent instead of just repeating the same one.
#         import_price = import_price[:, None, :].repeat(self.num_devices, axis=1)
#         export_price = export_price[:, None, :].repeat(self.num_devices, axis=1)

#         return import_price, export_price

#     def generate_solar_profile_real(
#         self,
#         max_power_list: jnp.ndarray,
#         solar_scaler_list: jnp.ndarray,
#     ) -> jnp.ndarray:
#         file_location = Path(
#             files("sageflex.data").joinpath("envs", "processed_reshaped_pv_data.npy")
#         )
#         solar_profile = np.load(file_location)
#         solar_profile = self._interp_profile(solar_profile, axis=1)
#         solar_profile = solar_profile[: self.data_size]
#         solar_profile = solar_profile[:, None, :].repeat(self.num_devices, axis=1)
#         # normalise by each device across the whole dataset
#         solar_profile = solar_profile / solar_profile.max(axis=(0, 2), keepdims=True)
#         # scale by max_power_list to get physical units (kW)
#         solar_profile = (
#             solar_profile
#             * max_power_list.reshape([1, self.num_devices, 1])
#             * solar_scaler_list.reshape([1, self.num_devices, 1])
#         )
#         # Mild intra-day fluctuation
#         profile_seed = int(getattr(self, "profile_seed", 42))
#         key_step = jax.random.PRNGKey(profile_seed + 303)
#         step_scale = jax.random.uniform(
#             key_step,
#             shape=(self.data_size, self.num_devices, self.episode_length),
#             minval=0.7,
#             maxval=1.3,
#         )
#         solar_profile = solar_profile * step_scale
#         return solar_profile

#     def generate_demand_profile_real(
#         self,
#         max_power_list: jnp.ndarray,
#         network_seed: int = 42,
#     ) -> jnp.ndarray:
#         file_location = Path(
#             files("sageflex.data").joinpath(
#                 "envs", "processed_reshaped_res_load_data.npy"
#             )
#         )  # shape (121 days, 2310 households, 48)
#         demand_profile = np.load(file_location)

#         # select a random subset of households for our agents
#         # This is not the modern way of doing this.
#         np.random.seed(network_seed)  # for reproducibility
#         selected_households = np.random.choice(
#             demand_profile.shape[1], size=self.num_devices, replace=False
#         )

#         demand_profile = demand_profile[
#             :, selected_households, :
#         ]  # shape (121 days, num_agents, 48)
#         demand_profile = self._interp_profile(demand_profile, axis=2)
#         demand_profile = demand_profile[: self.data_size]
#         # normalise by each device across the whole dataset
#         demand_profile = demand_profile / demand_profile.max(axis=(0, 2), keepdims=True)
#         # scale by max_power_list to get physical units (kW)
#         demand_profile = demand_profile * max_power_list.reshape(
#             [1, self.num_devices, 1]
#         )
#         return demand_profile

#     def generate_outdoor_temperature_profile_real(self) -> jnp.ndarray:
#         file_location = Path(
#             files("sageflex.data").joinpath("envs", "processed_reshaped_temp_data.npy")
#         )  # shape (N_day, 48)
#         temp_profile = np.load(file_location)
#         temp_profile = self._interp_profile(temp_profile, axis=1)
#         temp_profile = temp_profile[: self.data_size]
#         temp_profile = temp_profile[:, None, :].repeat(self.num_devices, axis=1)
#         return jnp.asarray(temp_profile, dtype=jnp.float32)

#     ################################################
#     ############# OXFORD ###########################
#     ################################################

#     def generate_outdoor_temperature_profile_oxford(
#         self, csv_filename: str = "ninja_temp_oxford_2019_raw.csv"
#     ) -> jnp.ndarray:
#         """
#         Load Oxford outdoor temperature from CSV and build a profile tensor:
#             (Data, Agent, Time).
#         The hourly data are linearly interpolated to match `episode_length`.
#         """
#         csv_path = Path(files("sageflex.data")) / "envs" / csv_filename
#         df = pd.read_csv(csv_path, comment="#")
#         df["local_time"] = pd.to_datetime(df["local_time"])
#         df = df.sort_values("local_time")
#         df["date"] = df["local_time"].dt.date

#         daily_blocks = []
#         for _, g in df.groupby("date"):
#             temps = g["t2m"].to_numpy(dtype=np.float32)
#             if temps.shape[0] == 24:
#                 daily_blocks.append(temps)
#         if len(daily_blocks) == 0:
#             raise ValueError(f"No valid 24-hour temperature blocks found in {csv_path}")

#         daily = np.stack(daily_blocks, axis=0)  # [N_day, 24]
#         n_day = daily.shape[0]
#         day_indices = np.arange(self.data_size) % n_day
#         selected = daily[day_indices]  # [Data, 24]

#         x_hour = np.arange(24, dtype=np.float32)
#         x_target = np.linspace(0, 23, num=self.episode_length, dtype=np.float32)
#         interp = np.stack(
#             [np.interp(x_target, x_hour, d) for d in selected], axis=0
#         )  # [Data, Time]

#         profile = interp[:, None, :].repeat(
#             self.num_devices, axis=1
#         )  # [Data, Device, Time]
#         return jnp.asarray(profile, dtype=jnp.float32)

#     ################################################
#     ############# UTILS ############################
#     ################################################

#     def _interp_profile(self, raw_profile: np.ndarray, axis: int) -> jnp.ndarray:
#         x_orig = np.arange(raw_profile.shape[axis], dtype=np.float32)
#         x_target = np.linspace(
#             0, raw_profile.shape[axis] - 1, num=self.episode_length, dtype=np.float32
#         )
#         interp_fn = lambda d: np.interp(x_target, x_orig, d)
#         interp_profile = np.apply_along_axis(interp_fn, axis=axis, arr=raw_profile)
#         return jnp.asarray(interp_profile)


class GrainEpisodeProvider(BaseEpisodeProvider):
    """Episode provider using Google Grain."""

    def __init__(
        self,
        data_path: Path,
        episodes_per_batch: int,
        num_devices: int | None = None,
        episode_length: int | None = None,
        test_prop: float = 0.2,
        validation_prop: float = 0.0,
        seed: int = 42,
        artifacts_dir: Path | None = None,
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.episodes_per_batch = int(episodes_per_batch)
        self.test_prop = float(test_prop)
        self.validation_prop = float(validation_prop)

        from .grain_sources import GrainEpisodeDataSource

        self._data_source = GrainEpisodeDataSource(
            dataset_dir=self.data_path,
            artifacts_dir=artifacts_dir,
        )
        self.manifest = self._data_source.manifest
        self.num_devices = int(self.manifest["num_devices"])
        self.episode_length = int(self.manifest["episode_windows"]["episode_length"])
        self.validate_num_devices_compatibility(
            expected_num_devices=self.num_devices,
            configured_num_devices=num_devices,
        )
        self.validate_episode_length_compatibility(
            expected_episode_length=self.episode_length,
            configured_episode_length=episode_length,
        )

        self.num_episode_blocks = len(self._data_source)
        if self.num_episode_blocks <= 0:
            raise ValueError("No episode windows found in artifacts data source.")

        self.rng = np.random.default_rng(seed)
        self.initialize_epoch_state(self._build_split_epoch_blocks())
        self._normalization_stats = self._load_or_build_normalization_stats()

    def _build_split_epoch_blocks(self) -> dict[str, np.ndarray]:
        return self.build_split_epoch_blocks(
            num_episode_blocks=self.num_episode_blocks,
            test_prop=self.test_prop,
            validation_prop=self.validation_prop,
            rng=self.rng,
        )

    def _load_or_build_normalization_stats(self) -> dict[str, dict[str, chex.Array]]:
        try:
            stats_rel_path = self.manifest["normalization_stats"]["path"]
            stats_npz = np.load(self._data_source.artifacts_dir / stats_rel_path)
            stats_by_split: dict[str, dict[str, chex.Array]] = {}
            for split in ("train", "test", "validation"):
                stats_by_split[split] = {
                    "import_price_min": jnp.asarray(
                        stats_npz[f"{split}.import_price_min"], dtype=jnp.float32
                    ),
                    "import_price_max": jnp.asarray(
                        stats_npz[f"{split}.import_price_max"], dtype=jnp.float32
                    ),
                    "export_price_min": jnp.asarray(
                        stats_npz[f"{split}.export_price_min"], dtype=jnp.float32
                    ),
                    "export_price_max": jnp.asarray(
                        stats_npz[f"{split}.export_price_max"], dtype=jnp.float32
                    ),
                    "net_demand_min": jnp.asarray(
                        stats_npz[f"{split}.net_demand_min"], dtype=jnp.float32
                    ),
                    "net_demand_max": jnp.asarray(
                        stats_npz[f"{split}.net_demand_max"], dtype=jnp.float32
                    ),
                    "outdoor_temp_min": jnp.asarray(
                        stats_npz[f"{split}.outdoor_temp_min"], dtype=jnp.float32
                    ),
                    "outdoor_temp_max": jnp.asarray(
                        stats_npz[f"{split}.outdoor_temp_max"], dtype=jnp.float32
                    ),
                }
            return stats_by_split
        except Exception:
            return self.build_normalization_stats_from_episode_reader()

    def configure_splits(
        self, *, test_prop: float, validation_prop: float = 0.0
    ) -> None:
        self.test_prop = float(test_prop)
        self.validation_prop = float(validation_prop)
        self.initialize_epoch_state(self._build_split_epoch_blocks())
        self._normalization_stats = self._load_or_build_normalization_stats()

    def __iter__(self):
        self.begin_epoch(rng=self.rng)
        return self

    def read_episode_by_block_id(self, block_id: int) -> dict[str, np.ndarray]:
        return self._data_source[int(block_id)]

    def get_normalization_stats(
        self, split: str | None = None
    ) -> dict[str, chex.Array]:
        selected_split = self._normalize_split_name(split or self.split)
        return self._normalization_stats[selected_split]


def _reshape_signal_with_device_axis(
    name: str,
    df: pd.DataFrame,
    time_col: str = "time_idx",
    device_col: str = "device_id",
) -> pd.DataFrame:
    """Pivots long-form dataframes into wide-form independently.

    Leaves dataframes without a device column untouched (except for setting the time index).
    """
    # # Ensure the time column is a normal column we can work with
    # if time_col not in df.columns and df.index.name == time_col:
    #     df = df.reset_index()

    # Dynamically find the value column (anything that isn't time or device)
    val_cols = [c for c in df.columns if c not in (time_col, device_col)]
    if not val_cols:
        raise ValueError(f"Signal '{name}' has no value column to pivot.")
    if len(val_cols) > 1:
        raise ValueError(
            f"Signal '{name}' has multiple value columns {val_cols}; unable to pivot."
        )
    val_col = val_cols[0]

    # Pivot: Rows become time, Columns become the specific devices for this signal
    pivoted = df.pivot(index=time_col, columns=device_col, values=val_col)

    return pivoted
