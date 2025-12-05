import importlib
from pathlib import Path

def gather_envs() -> list[str]:
    root = Path(__file__).parent / "envs"
    paths = list(root.glob("*.py"))
    return [p.stem for p in paths if p.stem != "__init__"]

def main() -> None:
    for env in gather_envs():
        importlib.import_module(f"sageflex.envs.{env}")

