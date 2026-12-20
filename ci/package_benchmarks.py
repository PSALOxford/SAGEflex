"""Archive the certified paper inputs or one optional profile dataset locally."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from sageflex.project import PAPER_DATASETS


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
    archive = Path(f"sageflex-{stem}-{version('sageflex')}.zip")
    inputs = {}
    for prefix, folder in profiles.items():
        certificate = folder / "verification.json"
        hashes = json.loads(certificate.read_text(encoding="utf-8"))["files"]
        for name, expected in hashes.items():
            with (folder / name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Profile differs from verification.json in {folder.name}/{name}")
        for name in (*hashes, "verification.json", "encoding.json", "DATA_LICENSES.md"):
            path = folder / name
            if path.is_file():
                inputs[f"{prefix}/{name}"] = path
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for name, path in inputs.items():
            bundle.write(path, name)
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(archive.resolve())


if __name__ == "__main__":
    main()
