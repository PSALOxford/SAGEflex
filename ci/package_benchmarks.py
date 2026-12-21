"""Archive the certified paper inputs or one optional profile dataset locally."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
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
    args = parser.parse_args()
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
        for path in verified_profile_files(folder):
            inputs[f"{prefix}/{path.relative_to(folder).as_posix()}"] = path
    write_archive(stem, inputs)


if __name__ == "__main__":
    main()
