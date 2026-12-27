"""Archive the certified paper inputs or one optional profile dataset locally."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from sageflex.project import PAPER_DATASETS


def verified_profile_files(folder: Path) -> list[Path]:
    """Return the certified inputs and their distribution metadata."""
    hashes = json.loads((folder / "verification.json").read_text(encoding="utf-8"))["files"]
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


def split_paper_data(source: Path, destination: Path) -> None:
    """Reserve the last days of the original annual profiles for evaluation."""
    import pandas as pd
    from sageflex.data.verification import verify_data_package

    verified_profile_files(source)
    manifest = json.loads((source / "manifest.json").read_text())
    axis = json.loads((source / "verification.json").read_text())["time_axis"]
    test_steps = 31 * 86400 // manifest["time_axis"]["interval_seconds"]
    boundary = axis["num_steps"] - test_steps
    time_column = manifest["time_axis"]["column"]
    train, test = destination / "train", destination / "test"
    for folder in (train, test):
        folder.mkdir(parents=True)
        for name in ("manifest.json", "DATA_LICENSES.md", "provenance.json", "encoding.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, folder / name)
    for name in dict.fromkeys(group["file"] for group in manifest["groups"].values()):
        # Preserve source IDs, time indices and all signal digits across chunk boundaries.
        for index, chunk in enumerate(pd.read_csv(source / name, dtype=str, keep_default_na=False,
                                                  chunksize=250_000)):
            if index == 0:
                split_time = int(chunk[time_column].iloc[0]) + boundary * manifest["time_axis"]["step"]
            training = chunk[time_column].astype(int) < split_time
            for folder, rows in ((train, training), (test, ~training)):
                chunk.loc[rows].to_csv(folder / name, index=False, mode="a", header=index == 0)
    config = None
    if "profile_clock" in manifest["groups"]:
        # Only the network schema is needed to verify CS4's global clock signal.
        from runpy import run_path

        project = Path(__file__).resolve().parents[1] / "demonstration_projects/case_study_4"
        settings = run_path(str(project / "conf/config.py"))["experiment"](feeders=2, agents_per_feeder=3)
        config = settings["algorithm"].config_class(**settings)
    for folder in (train, test):
        verify_data_package(folder, config=config)


def write_archive(stem: str, inputs: dict[str, Path]) -> None:
    archive = Path(f"sageflex-{stem}-{version('sageflex')}.zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for name, path in inputs.items():
            bundle.write(path, name)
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
