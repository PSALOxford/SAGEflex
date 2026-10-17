"""Load Python experiments and retain their project-local source imports."""

from __future__ import annotations

import builtins
from collections.abc import Iterator, Sequence
from copy import deepcopy
from os import PathLike
from contextlib import contextmanager
import hashlib
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import RLock
from types import CodeType, ModuleType
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from sageflex.algorithms.config import BaseTrainingConfig


_IMPORT_LOCK = RLock()
_ACTIVE_PROJECT: ProjectImports | None = None
# A synthetic name cannot shadow an ordinary Python import such as cfg.py.
CONFIG_MODULE_NAME = "<sageflex_config>"


class _ProjectSourceLoader(SourceFileLoader):
    def __init__(self, name: str, path: str, project: ProjectImports) -> None:
        super().__init__(name, path)
        self.project = project

    def get_code(self, fullname: str) -> CodeType:
        # Execute the source that artifacts capture, not a stale .pyc accepted
        # because an equal-length edit shares its whole-second timestamp.
        source_path = self.get_filename(fullname)
        source = self.get_data(source_path)
        self.project.loaded_source_hashes[source_path] = hashlib.sha256(
            source
        ).hexdigest()
        return self.source_to_code(source, source_path)

    def exec_module(self, module: ModuleType) -> None:
        # Functions retain this dictionary even after the global import scope
        # exits. Only project modules receive it; process builtins are unchanged.
        module.__dict__["__builtins__"] = {
            **vars(builtins),
            "__import__": self.project.import_module,
        }
        super().exec_module(module)


class ProjectImports(MetaPathFinder):
    """Retain local modules while delegating Python import semantics to Python.

    Canonical names remain unchanged for source provenance. A module's private
    import function activates its owning project only while importing, not for
    the lifetime of an environment, learner or compiled numerical step.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.modules: dict[str, ModuleType] = {}
        self.loaded_source_hashes: dict[str, str] = {}
        self.module_names = {CONFIG_MODULE_NAME}
        for path in root.rglob("*.py"):
            parts = path.relative_to(root).parts[:-1]
            if path.name != "__init__.py":
                parts = (*parts, path.stem)
            for length in range(1, len(parts) + 1):
                self.module_names.add(".".join(parts[:length]))
        self.top_level_names = {name.split(".", 1)[0] for name in self.module_names}

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname not in self.module_names:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if (
            spec is not None
            and isinstance(spec.loader, SourceFileLoader)
            and spec.origin is not None
            and Path(spec.origin).resolve().is_relative_to(self.root)
        ):
            spec.loader = _ProjectSourceLoader(fullname, spec.origin, self)
            return spec
        return None

    def load_config(self, path: Path) -> ModuleType:
        with self.activate():
            loader = _ProjectSourceLoader(CONFIG_MODULE_NAME, str(path), self)
            spec = spec_from_file_location(CONFIG_MODULE_NAME, path, loader=loader)
            if spec is None:
                raise ImportError(f"Could not load config module from {str(path)!r}.")
            module = module_from_spec(spec)
            sys.modules[CONFIG_MODULE_NAME] = module
            loader.exec_module(module)
            return module

    def import_module(
        self,
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> ModuleType:
        with self.activate() as restores_modules:
            module = builtins.__import__(name, globals, locals, fromlist, level)
            if (
                restores_modules
                and module.__name__.split(".", 1)[0] in self.top_level_names
            ):
                # IMPORT_FROM runs after this function returns. Resolve its
                # circular-import fallback here, before foreign modules return
                # to sys.modules, so a missing local child cannot borrow one.
                for member in fromlist or ():
                    if member == "*" or hasattr(module, member):
                        continue
                    child = sys.modules.get(f"{module.__name__}.{member}")
                    if child is None:
                        raise ImportError(
                            f"cannot import name {member!r} from {module.__name__!r} "
                            f"in project {str(self.root)!r}"
                        )
                    setattr(module, member, child)
            return module

    def _current_modules(self) -> dict[str, ModuleType]:
        # Include the whole package subtree, even children absent in this
        # project; otherwise Python could return another project's cached child.
        return {
            name: module
            for name, module in sys.modules.copy().items()
            if name.split(".", 1)[0] in self.top_level_names
        }

    @contextmanager
    def activate(self) -> Iterator[bool]:
        """Install this scope; yield whether its exit restores foreign modules."""
        global _ACTIVE_PROJECT
        # Serialise temporary import state across project scopes. Reentrant
        # imports within the same project use Python's in-progress module cache.
        with _IMPORT_LOCK:
            if _ACTIVE_PROJECT is self:
                yield False
                return
            previous_project = _ACTIVE_PROJECT
            if previous_project is not None:
                previous_project.modules = previous_project._current_modules()
            previous_modules = self._current_modules()
            if previous_project is not None:
                previous_modules.update(previous_project.modules)
            previous_path = sys.path[:]
            previous_bytecode = sys.dont_write_bytecode
            for name in previous_modules:
                sys.modules.pop(name, None)
            sys.modules.update(self.modules)
            if previous_project is not None:
                # An inner project must not find missing dependencies through
                # the outer project's temporary search path.
                sys.path[:] = [
                    path for path in sys.path if path != str(previous_project.root)
                ]
            sys.path.insert(0, str(self.root))
            sys.meta_path.insert(0, self)
            sys.dont_write_bytecode = True
            _ACTIVE_PROJECT = self
            try:
                yield True
            finally:
                self.modules = self._current_modules()
                for name in self.modules:
                    sys.modules.pop(name, None)
                sys.modules.update(previous_modules)
                if previous_project is not None:
                    sys.modules.update(previous_project.modules)
                sys.path[:] = previous_path
                sys.meta_path.remove(self)
                sys.dont_write_bytecode = previous_bytecode
                _ACTIVE_PROJECT = previous_project


def _load_config_source(
    config_path: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    path = Path(config_path).resolve()
    local_source = path.parent / "local_source"
    import_root = local_source if local_source.is_dir() else path.parent
    project = ProjectImports(import_root)
    config_module = project.load_config(path)
    return dict(config_module.config), project.loaded_source_hashes


def _build_config(
    raw_config: dict[str, Any],
    *,
    config_source_path: str | None = None,
    loaded_source_hashes: dict[str, str] | None = None,
) -> BaseTrainingConfig:
    from sageflex.data.profile_manifest import require_data_subpath

    algorithm_definition = raw_config["algorithm"]
    config_class = algorithm_definition.config_class
    values = deepcopy(
        {name: value for name, value in raw_config.items() if name != "algorithm"}
    )
    values["algorithm"] = algorithm_definition
    config = config_class(
        **values,
        config_source_path=config_source_path,
        _loaded_source_hashes=(
            {} if loaded_source_hashes is None else loaded_source_hashes
        ),
    )

    require_data_subpath(config.data_path)
    return config


def load_config(config_path: str | PathLike[str]) -> Any:
    config_source_path = str(Path(config_path).resolve())
    raw_config, loaded_source_hashes = _load_config_source(config_source_path)
    return _build_config(
        raw_config,
        config_source_path=config_source_path,
        loaded_source_hashes=loaded_source_hashes,
    )
