from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import jax.numpy as jnp
import jax
import chex
import pandas as pd

from .validation.validator import (
    load_and_preprocess_dataset,
)


EpisodeBatch: TypeAlias = dict[str, chex.Array]


class BaseEpisodeProvider:
    """Base class for episode providers."""

    def __iter__(self):
        return self

    def __next__(self) -> EpisodeBatch:
        raise NotImplementedError("Subclasses must implement __next__() method.")

    @staticmethod
    def resolve_time_axis_type_and_cadence(
        manifest: dict[str, Any],
    ) -> tuple[str, int | pd.Timedelta]:
        time_axis = manifest["time_axis"]
        time_axis_type = str(time_axis["type"])
        if time_axis_type == "index":
            return time_axis_type, int(time_axis["step"])
        if time_axis_type == "datetime":
            return time_axis_type, pd.Timedelta(
                minutes=int(time_axis["frequency_minutes"])
            )
        raise ValueError(f"Unsupported time_axis.type [{time_axis_type}]")

    @staticmethod
    def normalize_time_index(time_index: pd.Index, *, time_axis_type: str) -> pd.Index:
        if time_axis_type == "index":
            return pd.Index(pd.to_numeric(time_index, errors="raise").astype(int))
        if time_axis_type == "datetime":
            return pd.DatetimeIndex(
                pd.to_datetime(time_index, format="ISO8601", errors="raise")
            )
        raise ValueError(f"Unsupported time_axis.type [{time_axis_type}]")


class InMemoryEpisodeProvider(BaseEpisodeProvider):
    """Episode provider that generates data in memory."""

    def __init__(
        self,
        data_path: Path,
        num_devices: int,
        episode_length: int,
        episodes_per_batch: int,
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
        self.data_path = Path(data_path)
        self.num_devices = num_devices
        self.episode_length = episode_length
        self.episodes_per_batch = episodes_per_batch

        self._load_timeseries_data()
        self.time_axis_type, self.cadence = self.resolve_time_axis_type_and_cadence(
            self.manifest
        )
        for signal_name, df in self.signal_data.items():
            normalized_idx = self.normalize_time_index(
                pd.Index(df.index), time_axis_type=self.time_axis_type
            )
            df.index = normalized_idx
            self.signal_data[signal_name] = df
        self.shared_index, self.episode_blocks = find_common_contiguous_blocks(
            time_cols=[df.index for df in self.signal_data.values()],
            cadence=self.cadence,
            min_episode_length=self.episode_length,
        )
        self.num_episode_blocks = len(self.episode_blocks)

        # randomise the order of valid blocks to ensure variety in training batches.
        # Then just iterate through them sequentially, reshuffling when we reach the end.
        self.rng = np.random.default_rng(seed)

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
            if "device_id" not in df.columns:
                continue
            self.signal_data[signal] = _reshape_signal_with_device_axis(
                name=signal,
                df=df,
                time_col="time",
                device_col="device_id",
            )

    def __iter__(self):
        self.rng.shuffle(self.episode_blocks)
        self._current_block_idx = 0
        return self

    def __next__(self) -> EpisodeBatch:
        # Temporary storage to accumulate episodes for this batch
        accumulated_data = {name: [] for name in self.signal_data.keys()}

        # Target the first signal key to check batch accumulation progress
        first_signal = list(accumulated_data.keys())[0]

        while len(accumulated_data[first_signal]) < self.episodes_per_batch:
            # --- END OF EPOCH CHECK ---
            if self._current_block_idx >= len(self.episode_blocks):
                # Stop if we run out of episodes before filling the batch.
                # Keeps JAX array shapes perfectly static across epochs.
                raise StopIteration

            # Pull the next sequential block (the exact episode range)
            start_pos, end_pos = self.episode_blocks[self._current_block_idx]
            self._current_block_idx += 1

            # Slice the entire timeline for this pre-carved episode block
            target_timeline = self.shared_index[start_pos:end_pos]

            # Extract slices directly using the full target timeline
            for signal_name, df in self.signal_data.items():
                time_slice = df.loc[target_timeline].to_numpy()  # Shape: (Time, Device)
                accumulated_data[signal_name].append(time_slice)

        # Vectorized batch assembly for JAX
        batch: EpisodeBatch = {}
        for signal_name, episodes_list in accumulated_data.items():
            stacked = np.stack(episodes_list, axis=0)  # (Batch, Time, Device)
            transposed = np.transpose(stacked, (0, 2, 1))  # (Batch, Device, Time)
            contiguous_numpy = np.ascontiguousarray(transposed, dtype=np.float32)

            batch[signal_name] = jax.device_put(jnp.asarray(contiguous_numpy))

        return batch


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

    pass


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


def find_common_contiguous_blocks(
    time_cols: list[pd.Index],
    cadence: int | pd.Timedelta,
    min_episode_length: int,
) -> tuple[pd.Index, list[tuple[int, int]]]:
    """Finds continuous blocks of steps common across all signals sharing a uniform cadence.

    Args:
        signal_data: Dict of wide-form DataFrames.
        cadence: The uniform step size (int or pd.Timedelta like '30min').
        min_episode_length: Minimum number of timesteps required for an episode.
    Returns:
        shared_index: A sorted Pandas Index containing all mutually available timesteps.
        valid_blocks: A list of (start_pos, end_pos) coordinate bounds relative to shared_index.
    """
    # 1. Find timestamps/indices present in every signal
    shared_index = time_cols[0]
    for col in time_cols[1:]:
        shared_index = shared_index.intersection(col)

    if shared_index.empty:
        return shared_index, []

    # Ensure chronological/numerical order
    shared_index = shared_index.sort_values()

    # Standardize cadence type if working with timestamps
    if isinstance(shared_index, pd.DatetimeIndex):
        cadence = pd.Timedelta(cadence)

    # 2. Compute deltas between steps. Wherever delta == cadence, it's contiguous.
    diffs = np.diff(shared_index)
    is_contiguous = diffs == cadence

    # 3. Identify the start and end boundaries of True blocks
    bounded = np.hstack(([False], is_contiguous, [False]))
    diff_boundary = np.diff(bounded.astype(int))

    starts = np.where(diff_boundary == 1)[0]
    ends = np.where(diff_boundary == -1)[0]

    valid_blocks = []
    for start, end in zip(starts, ends):
        # An interval block from 'start' to 'end' in differences
        # translates to elements from 'start' to 'end + 1' in the index array
        num_elements = end - start + 1
        if num_elements >= min_episode_length:
            valid_blocks.append((int(start), int(end + 1)))

    return shared_index, valid_blocks
