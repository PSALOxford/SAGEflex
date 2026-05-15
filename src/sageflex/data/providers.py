from pathlib import Path
from importlib.resources import files

import numpy as np
import jax.numpy as jnp
import jax
import pandas as pd


class BaseEpisodeProvider:
    """Base class for episode providers."""

    pass


class InMemoryEpisodeProvider(BaseEpisodeProvider):
    """Episode provider that generates data in memory."""

    def __init__(
        self,
        data_path: Path,
        num_devices: int,
        episode_length: int,
        episodes_per_batch: int,
        data_size: int,
    ):
        """Episode provider that generates data in memory.

        Args:
            data_path: Path to data directory containing manifest.json and timeseries files.
            num_devices: Number of devices (agents) in the environment.
            episode_length: Number of timesteps per episode.
            episodes_per_batch: Number of episodes per training batch.
            data_size: Total number of episodes available in the dataset.
        """
        self.data_path = data_path
        self.num_devices = num_devices
        self.episode_length = episode_length
        self.episodes_per_batch = episodes_per_batch
        self.data_size = data_size

    #################################################
    ############# SIMPLE ############################
    #################################################

    def generate_demand_profile_simple(
        self,
        import_price: jnp.ndarray,
        solar_profile: jnp.ndarray,
    ) -> jnp.ndarray:
        # the output shape should be (Data, Agent, Time)
        base_shape = import_price / import_price.max()  # shape (Data, Agent, Time)

        demand_scaler = solar_profile.max(axis=[0, 2]) * 0.3
        demand_profile = base_shape * demand_scaler[None, :, None]

        profile_seed = int(getattr(self, "profile_seed", 42))
        key = jax.random.PRNGKey(profile_seed + 202)

        random_factors = jax.random.uniform(
            key, shape=demand_profile.shape, minval=0.7, maxval=1.3
        )
        demand_profile = demand_profile * random_factors

        return demand_profile

    #################################################
    ############## REAL #############################
    #################################################

    def generate_price_profile_real(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        # get the location of the current file
        file_location = Path(
            files("sageflex.data").joinpath("envs", "processed_reshaped_agile_data.npy")
        )
        arr = np.load(file_location)
        import_price = arr[0]  # shape (N_day, 48)
        export_price = arr[1]  # shape (N_day, 48)
        # interpolate to match episode_length
        import_price = self._interp_profile(import_price, axis=1)
        export_price = self._interp_profile(export_price, axis=1)
        # select the first self.data_size days
        import_price = import_price[: self.data_size]
        export_price = export_price[: self.data_size]

        # for axis 1, we need to repeat it to the number of agents
        # TODO: This seems highly inefficient. If the price is the same for all agents, we should just keep it as (Data, Time) and broadcast in the env.
        # Is is possible that different agents have different prices? If so, this approach is fine, but we should consider generating different price profiles for each agent instead of just repeating the same one.
        import_price = import_price[:, None, :].repeat(self.num_devices, axis=1)
        export_price = export_price[:, None, :].repeat(self.num_devices, axis=1)

        return import_price, export_price

    def generate_solar_profile_real(
        self,
        max_power_list: jnp.ndarray,
        solar_scaler_list: jnp.ndarray,
    ) -> jnp.ndarray:
        file_location = Path(
            files("sageflex.data").joinpath("envs", "processed_reshaped_pv_data.npy")
        )
        solar_profile = np.load(file_location)
        solar_profile = self._interp_profile(solar_profile, axis=1)
        solar_profile = solar_profile[: self.data_size]
        solar_profile = solar_profile[:, None, :].repeat(self.num_devices, axis=1)
        # normalise by each device across the whole dataset
        solar_profile = solar_profile / solar_profile.max(axis=(0, 2), keepdims=True)
        # scale by max_power_list to get physical units (kW)
        solar_profile = (
            solar_profile
            * max_power_list.reshape([1, self.num_devices, 1])
            * solar_scaler_list.reshape([1, self.num_devices, 1])
        )
        # Mild intra-day fluctuation
        profile_seed = int(getattr(self, "profile_seed", 42))
        key_step = jax.random.PRNGKey(profile_seed + 303)
        step_scale = jax.random.uniform(
            key_step,
            shape=(self.data_size, self.num_devices, self.episode_length),
            minval=0.7,
            maxval=1.3,
        )
        solar_profile = solar_profile * step_scale
        return solar_profile

    def generate_demand_profile_real(
        self,
        max_power_list: jnp.ndarray,
        network_seed: int = 42,
    ) -> jnp.ndarray:
        file_location = Path(
            files("sageflex.data").joinpath(
                "envs", "processed_reshaped_res_load_data.npy"
            )
        )  # shape (121 days, 2310 households, 48)
        demand_profile = np.load(file_location)

        # select a random subset of households for our agents
        # This is not the modern way of doing this.
        np.random.seed(network_seed)  # for reproducibility
        selected_households = np.random.choice(
            demand_profile.shape[1], size=self.num_devices, replace=False
        )

        demand_profile = demand_profile[
            :, selected_households, :
        ]  # shape (121 days, num_agents, 48)
        demand_profile = self._interp_profile(demand_profile, axis=2)
        demand_profile = demand_profile[: self.data_size]
        # normalise by each device across the whole dataset
        demand_profile = demand_profile / demand_profile.max(axis=(0, 2), keepdims=True)
        # scale by max_power_list to get physical units (kW)
        demand_profile = demand_profile * max_power_list.reshape(
            [1, self.num_devices, 1]
        )
        return demand_profile

    def generate_outdoor_temperature_profile_real(self) -> jnp.ndarray:
        file_location = Path(
            files("sageflex.data").joinpath("envs", "processed_reshaped_temp_data.npy")
        )  # shape (N_day, 48)
        temp_profile = np.load(file_location)
        temp_profile = self._interp_profile(temp_profile, axis=1)
        temp_profile = temp_profile[: self.data_size]
        temp_profile = temp_profile[:, None, :].repeat(self.num_devices, axis=1)
        return jnp.asarray(temp_profile, dtype=jnp.float32)

    ################################################
    ############# OXFORD ###########################
    ################################################

    def generate_outdoor_temperature_profile_oxford(
        self, csv_filename: str = "ninja_temp_oxford_2019_raw.csv"
    ) -> jnp.ndarray:
        """
        Load Oxford outdoor temperature from CSV and build a profile tensor:
            (Data, Agent, Time).
        The hourly data are linearly interpolated to match `episode_length`.
        """
        csv_path = Path(files("sageflex.data")) / "envs" / csv_filename
        df = pd.read_csv(csv_path, comment="#")
        df["local_time"] = pd.to_datetime(df["local_time"])
        df = df.sort_values("local_time")
        df["date"] = df["local_time"].dt.date

        daily_blocks = []
        for _, g in df.groupby("date"):
            temps = g["t2m"].to_numpy(dtype=np.float32)
            if temps.shape[0] == 24:
                daily_blocks.append(temps)
        if len(daily_blocks) == 0:
            raise ValueError(f"No valid 24-hour temperature blocks found in {csv_path}")

        daily = np.stack(daily_blocks, axis=0)  # [N_day, 24]
        n_day = daily.shape[0]
        day_indices = np.arange(self.data_size) % n_day
        selected = daily[day_indices]  # [Data, 24]

        x_hour = np.arange(24, dtype=np.float32)
        x_target = np.linspace(0, 23, num=self.episode_length, dtype=np.float32)
        interp = np.stack(
            [np.interp(x_target, x_hour, d) for d in selected], axis=0
        )  # [Data, Time]

        profile = interp[:, None, :].repeat(
            self.num_devices, axis=1
        )  # [Data, Device, Time]
        return jnp.asarray(profile, dtype=jnp.float32)

    ################################################
    ############# UTILS ############################
    ################################################

    def _interp_profile(self, raw_profile: np.ndarray, axis: int) -> jnp.ndarray:
        x_orig = np.arange(raw_profile.shape[axis], dtype=np.float32)
        x_target = np.linspace(
            0, raw_profile.shape[axis] - 1, num=self.episode_length, dtype=np.float32
        )
        interp_fn = lambda d: np.interp(x_target, x_orig, d)
        interp_profile = np.apply_along_axis(interp_fn, axis=axis, arr=raw_profile)
        return jnp.asarray(interp_profile)


class GrainEpisodeProvider(BaseEpisodeProvider):
    """Episode provider using Google Grain."""

    pass
