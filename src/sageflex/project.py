"""Create isolated research projects and resolve paths for live and saved configs."""

from __future__ import annotations

from hashlib import file_digest
from importlib.metadata import version
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import shutil
import tomllib
from zipfile import ZipFile


PAPER_DATASETS = {
    "case_study_1": "distnet",
    "case_study_3": "policy_gallery",
    "case_study_4": "cs4_ieee8500_single_device_20261116",
}
DEMOS = (
    "ev_charging", "environment_coupling",
    "case_study_1", "case_study_2", "case_study_3", "case_study_4",
)
PACKAGES = ("algorithms", "devices", "envs", "networks", "conf", "conf/sweeps", "scripts", "visualisation")
DIRECTORIES = ("data", "results/runs", "results/figures", "results/tables", "results/anchor")


def _is_project(directory: Path) -> bool:
    manifest = directory / "pyproject.toml"
    if not manifest.is_file():
        return False
    with manifest.open("rb") as stream:
        return "sageflex" in tomllib.load(stream).get("tool", {})


def owning_project(start: Path) -> Path | None:
    """Find the closest explicit SAGEflex project containing a directory."""
    for directory in (start, *start.parents):
        if _is_project(directory):
            return directory
    return None


def project_root(config_path: str | Path | None = None) -> Path:
    """Resolve the nearest SAGEflex project. Plain configs can also use a Python project."""
    start = Path.cwd().resolve() if config_path is None else Path(config_path).expanduser().resolve().parent
    project = owning_project(start)
    if project is not None:
        return project
    for directory in (start, *start.parents):
        if (directory / "pyproject.toml").is_file():
            return directory
    if config_path is not None:
        return project_root()
    return start


def source_root(config_path: Path) -> Path:
    """Use one import root for live configs, standalone files and saved runs."""
    root = project_root(config_path)
    saved_run = (config_path.parent / "metadata.json").is_file()
    sweep = (config_path.parent / "sweep.json").is_file()
    if config_path.is_relative_to(root) and (saved_run or sweep or (root / "pyproject.toml").is_file()):
        return root
    return config_path.parent


def copy_local_package(root: Path) -> None:
    """Keep uv projects portable before SAGEflex is published on PyPI."""
    library = Path(__file__).resolve().parent
    source = library.parent / "sageflex_examples"
    if not source.is_dir():
        source = library.parents[1]
    package = root / ".sageflex"
    shutil.copytree(library, package / "src/sageflex", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("pyproject.toml", "LICENSE", "README.md"):
        shutil.copyfile(source / name, package / name)


def copy_demo(source: Path, destination: Path) -> None:
    """Copy only the maintained files, excluding private inputs and previous runs."""
    patterns = (
        "README.md", ".gitignore", "pyproject.toml", "uv.lock",
        "algorithms/*.py", "devices/*.py", "envs/*.py", "networks/*.py", "conf/**/*.py",
        "scripts/*.py", "scripts/*.sh", "visualisation/*.py", "visualisation/plot.ipynb",
        "data/__init__.py", "data/charging_inputs/*.py", "data/charging_inputs/*.csv",
        "data/wrappers.patch", "data/matpower/*.gz", "data/sparse-solver-timings.csv.gz",
        "results/anchor/ec4c6cd/**/*", "results/anchor/isambard-20261216/**/*",
        "results/anchor/training/fleet-sampling.npz",
    )
    for pattern in patterns:
        for path in source.glob(pattern):
            if path.is_file() and "__pycache__" not in path.parts:
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    if source.name in ("ev_charging", "environment_coupling"):
        runpy.run_path(str(destination / "scripts/prepare_data.py"), run_name="__main__")


def copy_paper_inputs(archive: Path, name: str, destination: Path) -> None:
    """Keep the profile paths listed in the dataset's verification record."""
    dataset = PAPER_DATASETS[name]
    prefix = f"{name}/data/{dataset}/"
    folder = (destination / "data" / dataset).resolve()
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir() or not member.filename.startswith(prefix):
                continue
            target = (folder / member.filename.removeprefix(prefix)).resolve()
            if not target.is_relative_to(folder):
                raise ValueError(f"Archive path outside {dataset}: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _extract_release(name: str, root: Path, directory: Path | None) -> None:
    """Verify and extract a version-matched local or hosted archive."""
    from urllib.request import urlretrieve

    release = version("sageflex")
    archive = f"sageflex-{name}-{release}.zip"
    with TemporaryDirectory() as temporary:
        if directory is None:
            directory = Path(temporary)
            base = f"https://github.com/PSALOxford/SAGEflex/releases/download/v{release}"
            for filename in (archive + ".sha256", archive):
                urlretrieve(f"{base}/{filename}", directory / filename)
        expected = (directory / (archive + ".sha256")).read_text().split()[0]
        with (directory / archive).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {archive}")
            with ZipFile(stream) as bundle:
                bundle.extractall(root)


def download_dataset(dataset: str) -> Path:
    """Install an optional dataset and return its directory.

    Run this from the target project or one of its subdirectories.
    The dataset name selects a versioned archive, for example ``"clnr-data"``.
    SAGEflex checks the archive checksum before extraction and leaves an
    existing ``data/<dataset>/`` directory unchanged.
    """
    destination = project_root() / "data" / dataset
    if destination.exists():
        print(f"Keeping existing {destination}")
        return destination

    resources = os.getenv("SAGEFLEX_RESOURCES")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary)
        _extract_release(f"profiles-{dataset}", root, Path(resources) if resources else None)
        profiles = root / dataset
        description = dataset
        if dataset == "clnr-data":
            import numpy as np

            count = np.load(profiles / "demand.npy", mmap_mode="r", allow_pickle=False).shape[0]
            description = f"{count} CLNR household profiles"
        profiles.rename(destination)
    print(f"Installed {description} in {destination}")
    return destination


def init_project(directory: str | Path, *, demo: str | None = None, demos: bool = False) -> Path:
    """Create a project in a new or empty directory and return its absolute path.

    By default the project is blank. Set ``demo`` to a project name such as
    ``"ev_charging"`` or use ``demos=True`` to create all demonstrations in
    separate subdirectories. The working directory stays unchanged.
    """
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Choose a new or empty project directory: {root}")
    if demos:
        for name in DEMOS:
            init_project(root / name, demo=name)
        return root

    resources = os.getenv("SAGEFLEX_RESOURCES")
    if demo is None:
        templates = Path(__file__).parent / "templates"
        for filename in ("pyproject.toml", "uv.lock", "README.md"):
            shutil.copyfile(templates / filename, root / filename)
        shutil.copyfile(templates / "gitignore", root / ".gitignore")
    else:
        checkout = Path(__file__).resolve().parents[2] / "demonstration_projects" / demo
        if not resources and Path(__file__).parent.parent.name == "src" and checkout.is_dir():
            copy_demo(checkout, root)
        else:
            _extract_release(demo, root, Path(resources) if resources else None)

    for name in PACKAGES:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "__init__.py").touch()
    for name in DIRECTORIES:
        (root / name).mkdir(parents=True, exist_ok=True)
    copy_local_package(root)
    if demo in PAPER_DATASETS:
        dataset = PAPER_DATASETS[demo]
        archive = Path(resources or ".") / f"sageflex-inputs-{version('sageflex')}.zip"
        if archive.is_file() and not (root / "data" / dataset).exists():
            copy_paper_inputs(archive, demo, root)
        if not (root / "data" / dataset).exists():
            print(f"{demo} can redraw its anchor results. For training, run `sageflex download {dataset}` in {root}.")
    return root
