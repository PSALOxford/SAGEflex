"""Build the optional demand-only resource from the original CLNR TC1a files."""

import json
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from package_benchmarks import write_archive

# Keep the same eligible households and calendar as the original profile library.
OMITTED_DAYS = [
    "2011-10-31",
    "2012-02-11",
    "2012-02-20",
    "2012-10-25",
    "2012-11-29",
    "2012-12-19",
    "2013-01-02",
]
SOURCES = (
    "CustomerTestCellDefinition.csv",
    "HalfHourlyDataSource.csv",
    "TrialMonitoringDataHH.csv",
)


def household_energy(source: Path) -> tuple[np.ndarray, pd.DatetimeIndex]:
    customers = pd.read_csv(source / SOURCES[0], encoding="latin1")
    providers = pd.read_csv(source / SOURCES[1], encoding="latin1")
    trial = customers.merge(providers, on="Location ID")
    selected = (
        (trial["Test Cell ID"] == "1a")
        & (trial["In/Out Region"] == 1)
        & (trial["Data provider"] == "Logica")
    )
    homes = pd.Index(np.sort(trial.loc[selected, "Location ID"].unique()))
    dates = pd.date_range("2011-05-01", "2013-05-07", freq="30min")
    dates = dates[~dates.normalize().isin(pd.to_datetime(OMITTED_DAYS))]
    dates = dates.drop(pd.Timestamp("2011-11-14 23:30"))
    timestamps = dates.strftime("%d/%m/%Y %H:%M:%S")
    energy = np.full((len(homes), len(dates)), np.nan)
    for rows in pd.read_csv(
        source / SOURCES[2], encoding="latin1", chunksize=750_000, low_memory=False
    ):
        home = homes.get_indexer(rows["Location ID"])
        slot = timestamps.get_indexer(rows["Date and Time of capture"])
        keep = (
            (home >= 0)
            & (slot >= 0)
            & (rows["Parameter Type and Units"] == "Consumption in period [kWh]")
        )
        energy[home[keep], slot[keep]] = rows.loc[keep, "Parameter"].to_numpy(dtype=float)
    eligible = np.isfinite(energy).sum(axis=1) > 0.99 * len(dates)
    print(f"Kept {eligible.sum()} of {len(homes)} households on {len(dates)} timestamps.")
    return energy[eligible], dates


def package_clnr(source: Path, folder: Path) -> None:
    energy, dates = household_energy(source)
    chosen = (dates >= "2012-01-01") & (dates < "2013-01-06")
    days = dates[chosen][::48].strftime("%Y-%m-%d").tolist()
    # These are fixed shape profiles. No kW conversion or runtime fitting is needed.
    missing = int(np.isnan(energy[:, chosen]).sum())
    print(
        "Whole days without readings:",
        np.isnan(energy[:, chosen].reshape(-1, 48)).all(axis=1).sum(),
    )
    filled = pd.DataFrame(energy.T).interpolate().to_numpy().T[:, chosen]
    if not np.isfinite(filled).all() or (filled.max(axis=1) <= 0).any():
        raise ValueError("Cannot normalize incomplete or zero demand profiles.")
    demand = filled / filled.max(axis=1, keepdims=True)
    np.save(folder / "demand.npy", demand.reshape(len(demand), 365, 48).astype(np.float32))
    hashes = {}
    for name in SOURCES:
        with (source / name).open("rb") as stream:
            hashes[name] = file_digest(stream, "sha256").hexdigest()
    provenance = {
        "source_sha256": hashes,
        "selection": "CLNR TC1a, Logica, In/Out Region 1, >99% coverage of the 35,040 retained half hours",
        "screening_interval_inclusive": ["2011-05-01 00:00", "2013-05-07 00:00"],
        "omitted_days": OMITTED_DAYS,
        "omitted_timestamp": "2011-11-14 23:30",
        "interpolation": "Linear by retained half-hour index per home before day selection",
        "filled_readings_in_selected_days": missing,
        "households": len(demand),
        "dates": days,
        "interval_seconds": 1800,
        "independent_segment_seconds": 86400,
        "normalization": "Half-hour kWh divided by that home's maximum over the 365 selected days",
        "resampling": "None",
    }
    (folder / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    notice = Path(__file__).with_name("CLNR.md")
    write_archive(
        "profiles-clnr-data",
        {
            "clnr-data/demand.npy": folder / "demand.npy",
            "clnr-data/provenance.json": folder / "provenance.json",
            "clnr-data/DATA_LICENSES.md": notice,
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with the three raw CLNR CSVs")
    with TemporaryDirectory() as temporary:
        package_clnr(parser.parse_args().source, Path(temporary))
