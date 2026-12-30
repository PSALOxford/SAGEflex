"""Archive the certified paper inputs or one optional profile dataset locally."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import shutil
from pathlib import Path
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZipFile

from sageflex.project import PAPER_DATASETS


def verified_profile_files(folder: Path, *, original: bool = False) -> list[Path]:
    """Return the certified inputs and their distribution metadata."""
    certificate = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
    hashes = certificate["files"]
    if not original and certificate.get("dataset_id") == PAPER_DATASETS["case_study_4"]:
        groups = certificate["groups"]
        if ("profile_clock" in groups or groups["solar"]["source_count"] != 8500
                or any(groups[name]["owner"] != "network" for name in ("solar", "demand"))):
            raise ValueError("Prepare CS4 meter profiles with --split-paper-data before packaging.")
    names = ("verification.json", "encoding.json", "DATA_LICENSES.md", "provenance.json")
    root = folder.resolve()
    files = []
    for name in (*hashes, *names):
        path = folder / name
        if name not in hashes and not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Profile path outside {folder.name}: {name}")
        if name in hashes:
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Profile differs from verification.json in {folder.name}/{name}")
        files.append(path)
    return files


def write_cs4_solar(path: Path, steps, solar, meters: int = 8500) -> None:
    """Write one perturbed unitless PV trace per meter."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pandas as pd

    def perturbations(step):
        key = jax.random.fold_in(jax.random.PRNGKey(345), step)
        return jax.random.uniform(key, (meters,), dtype=jnp.float64, minval=0.7, maxval=1.3)

    # Keep the original time indices across splits. Each network reuses the same rows.
    with jax.enable_x64():
        draw = jax.jit(jax.vmap(perturbations))
        profiles = np.empty((meters, len(steps)), dtype=np.float32)
        for start in range(0, len(steps), 256):
            window = slice(start, start + 256)
            profiles[:, window] = solar[window] * np.asarray(draw(steps[window])).T

    with path.open("w", newline="") as stream:
        for meter, profile in enumerate(profiles):
            pd.DataFrame({
                "time_idx": steps, "device_id": f"pv{meter:04d}", "solar__unitless": profile,
            }).to_csv(stream, index=False, header=meter == 0)


def split_paper_data(source: Path, destination: Path) -> None:
    """Reserve the last days of the original annual profiles for evaluation."""
    import pandas as pd
    from sageflex import verify_data

    verified_profile_files(source, original=True)
    manifest = json.loads((source / "manifest.json").read_text())
    axis = json.loads((source / "verification.json").read_text())["time_axis"]
    test_steps = 31 * 86400 // manifest["time_axis"]["interval_seconds"]
    boundary = axis["num_steps"] - test_steps
    time_column = manifest["time_axis"]["column"]
    cs4 = manifest["dataset_id"] == PAPER_DATASETS["case_study_4"]
    config = None
    metadata = ("DATA_LICENSES.md", "provenance.json")
    if cs4:
        from runpy import run_path

        del manifest["groups"]["profile_clock"]
        # CS4 assigns demand and PV to network meters, not controllable devices.
        project = Path(__file__).resolve().parents[1] / "demonstration_projects/case_study_4"
        settings = run_path(str(project / "conf/config.py"))["experiment"](feeders=2, agents_per_feeder=3)
        config = settings["algorithm"].config_class(**settings)
    else:
        metadata += ("manifest.json", "encoding.json")

    train, test = destination / "train", destination / "test"
    for folder in (train, test):
        folder.mkdir(parents=True)
        if cs4:
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in metadata:
            if (source / name).is_file():
                shutil.copyfile(source / name, folder / name)
    for name in dict.fromkeys(group["file"] for group in manifest["groups"].values()):
        if cs4 and name == "solar.csv":
            frame = pd.read_csv(source / name)
            for folder, rows in ((train, frame.iloc[:boundary]), (test, frame.iloc[boundary:])):
                write_cs4_solar(
                    folder / name, rows[time_column].to_numpy(dtype="int32"),
                    rows["solar__unitless"].to_numpy(dtype="float32"),
                )
            continue
        # Preserve source IDs, time indices and all signal digits across chunk boundaries.
        for index, chunk in enumerate(pd.read_csv(source / name, dtype=str, keep_default_na=False,
                                                  chunksize=250_000)):
            if index == 0:
                split_time = int(chunk[time_column].iloc[0]) + boundary * manifest["time_axis"]["step"]
            training = chunk[time_column].astype(int) < split_time
            for folder, rows in ((train, training), (test, ~training)):
                chunk.loc[rows].to_csv(folder / name, index=False, mode="a", header=index == 0)
    verify_data(destination, config=config)


def add_archive_member(bundle: ZipFile, path: Path, name: str | Path) -> None:
    """Compress CS4 profiles with bzip2 to fit GitHub's 2 GiB release asset limit."""
    if PAPER_DATASETS["case_study_4"] in Path(name).parts:
        bundle.write(path, name, compress_type=ZIP_BZIP2, compresslevel=9)
    else:
        bundle.write(path, name, compress_type=ZIP_DEFLATED, compresslevel=3)


def write_archive(stem: str, inputs: dict[str, Path]) -> None:
    archive = Path(f"sageflex-{stem}-{version('sageflex')}.zip")
    with ZipFile(archive, "x") as bundle:
        for name, path in inputs.items():
            add_archive_member(bundle, path, name)
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii", newline="\n")
    print(archive.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Parent of the paper profiles or the verified folder for --dataset.")
    parser.add_argument(
        "--dataset", action="store_true",
        help="Treat the supplied directory as a single verified profile package.",
    )
    parser.add_argument("--split-paper-data", type=Path, metavar="DESTINATION",
                        help="Separate an original CS3 or CS4 dataset before packaging.")
    args = parser.parse_args()
    if args.split_paper_data:
        split_paper_data(args.data, args.split_paper_data)
        return
    if args.dataset:
        folder = args.data.resolve()
        profiles = {folder.name: folder}
        stem = f"profiles-{folder.name}"
    else:
        profiles = {
            f"{case}/data/{dataset}": args.data / dataset
            for case, dataset in PAPER_DATASETS.items()
        }
        stem = "inputs"
    inputs = {}
    for prefix, folder in profiles.items():
        packages = (folder / "train", folder / "test") if (folder / "train").is_dir() else (folder,)
        for package in packages:
            for path in verified_profile_files(package):
                inputs[f"{prefix}/{path.relative_to(folder).as_posix()}"] = path
    write_archive(stem, inputs)


if __name__ == "__main__":
    main()
