"""Prepare the local uv dependency and verified inputs for each checkout demo."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from sageflex.project import DEMOS, init_project


def prepare_projects() -> None:
    """Leave existing local inputs, code and results alone."""
    projects = Path(__file__).resolve().parents[1] / "demonstration_projects"
    for name in DEMOS:
        project = projects / name
        with TemporaryDirectory() as temporary:
            demo = init_project(temporary, demo=name)
            for folder in (demo / ".sageflex", *(demo / "data").iterdir()):
                if folder.is_dir() and folder.name != "__pycache__":
                    destination = project / folder.relative_to(demo)
                    if not destination.exists():
                        shutil.copytree(folder, destination)
                        print(f"Prepared {name}/{folder.relative_to(demo)}")


if __name__ == "__main__":
    prepare_projects()
