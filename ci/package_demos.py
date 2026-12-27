"""Build private, version-matched demonstration archives without uploading them."""

from argparse import ArgumentParser
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from package_benchmarks import verified_profile_files
from sageflex.project import DEMOS, DIRECTORIES, PAPER_DATASETS, copy_demo, copy_paper_inputs


def package_demo(name: str, destination: Path, *, include_inputs: bool) -> None:
    """Archive one clean project. The CLI supplies the matching library on extraction."""
    archive = destination / f"sageflex-{name}-{version('sageflex')}.zip"
    with TemporaryDirectory() as temporary:
        project = Path(temporary)
        checkout = Path(__file__).resolve().parents[1]
        copy_demo(checkout / "demonstration_projects" / name, project)
        for directory in DIRECTORIES:
            (project / directory).mkdir(parents=True, exist_ok=True)
        dataset = PAPER_DATASETS.get(name)
        if dataset and include_inputs:
            inputs = checkout / f"sageflex-inputs-{version('sageflex')}.zip"
            copy_paper_inputs(inputs, name, project)
            folder = project / "data" / dataset
            packages = (folder,) if name == "case_study_1" else (folder / "train", folder / "test")
            allowed = {path for package in packages for path in verified_profile_files(package)}
            for path in folder.rglob("*"):
                if path.is_file() and path not in allowed:
                    raise ValueError(f"Unexpected paper input in {name}: {path.relative_to(folder)}")
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
            for path in sorted(project.rglob("*")):
                relative = path.relative_to(project)
                if "__pycache__" in relative.parts:
                    continue
                bundle.write(path, relative)
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii", newline="\n")
    print(archive)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--demo", choices=DEMOS)
    parser.add_argument("--include-inputs", action="store_true", help="Include verified paper profiles.")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for demo in (args.demo,) if args.demo else DEMOS:
        package_demo(demo, args.destination, include_inputs=args.include_inputs)
