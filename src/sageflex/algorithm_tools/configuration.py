"""Load Python experiments and retain their project-local source imports."""

from __future__ import annotations

import builtins
from collections.abc import Iterator, Sequence
from copy import deepcopy
from os import PathLike
from operator import index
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

from sageflex.project import source_root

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
        digest = hashlib.sha256(source).hexdigest()
        relative = Path(source_path).relative_to(self.project.root).as_posix()
        expected = self.project.recorded_files.get(relative)
        if expected is not None and digest != expected:
            raise ValueError(f"Run source_fingerprint mismatch in project module {relative}.")
        self.project.loaded_source_hashes[source_path] = digest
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

    def __init__(self, root: Path, recorded_files: dict[str, str] | None = None) -> None:
        self.root = root
        self.recorded_files = recorded_files or {}
        self.modules: dict[str, ModuleType] = {}
        self.loaded_source_hashes: dict[str, str] = {}
        # Inspect only importable names. A project can contain a large .venv and runs.
        self.top_level_names = {CONFIG_MODULE_NAME}
        self.top_level_names.update(path.stem for path in root.glob("*.py"))
        self.top_level_names.update(
            path.name for path in root.iterdir()
            if path.name.isidentifier() and (path / "__init__.py").is_file()
        )

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname.partition(".")[0] not in self.top_level_names:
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
        # The saved run can import classes defined in an importable config file.
        parts = path.relative_to(self.root).with_suffix("").parts
        name = ".".join(parts) if all(part.isidentifier() for part in parts) else CONFIG_MODULE_NAME
        self.top_level_names.add(name.partition(".")[0])
        with self.activate():
            loader = _ProjectSourceLoader(name, str(path), self)
            spec = spec_from_file_location(name, path, loader=loader)
            if spec is None:
                raise ImportError(f"Could not load config module from {str(path)!r}.")
            module = module_from_spec(spec)
            sys.modules[name] = module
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
    config_path: str, recorded_files: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    path = Path(config_path).resolve()
    project = ProjectImports(source_root(path), recorded_files)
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

    if config.episode_provider_factory is None:
        require_data_subpath(config.data_path)
    return config


def load_config(
    config_path: str | PathLike[str], *, recorded_files: dict[str, str] | None = None,
) -> Any:
    config_source_path = str(Path(config_path).resolve())
    raw_config, loaded_source_hashes = _load_config_source(config_source_path, recorded_files)
    return _build_config(
        raw_config,
        config_source_path=config_source_path,
        loaded_source_hashes=loaded_source_hashes,
    )


def snapshot_config(config: BaseTrainingConfig) -> BaseTrainingConfig:
    """Isolate settings from later edits while retaining the algorithm definition."""
    # Deferred project imports continue to update the loader's provenance record.
    hashes = config._loaded_source_hashes
    snapshot = deepcopy(config, {id(config.algorithm): config.algorithm, id(hashes): hashes})
    # Host batch sizes and chunk counters can exceed the range of a NumPy scalar.
    snapshot.num_parallel_envs = index(config.num_parallel_envs)
    for name in (
        "steps_per_environment_per_update",
        "episode_batch_size",
        "num_minibatches",
        "updates_per_chunk",
        "checkpoint_interval_chunks",
        "validation_interval_chunks",
    ):
        count = getattr(config, name, None)
        if count is not None:
            setattr(snapshot, name, index(count))
    snapshot.hours = float(config.hours)
    snapshot.dt = float(config.dt)
    snapshot.resolve_selection()
    return snapshot


def config_source(config: BaseTrainingConfig, resolved: dict[str, Any]) -> str:
    """Write the final inputs as a regular, editable Python configuration."""
    from dataclasses import fields, is_dataclass
    from textwrap import indent

    import jax
    import numpy as np

    from .artifacts import ArtifactReference

    imports: set[str] = set()

    def reference(module, name):
        imports.add(f"import {module}")
        return f"{module}.{name}"

    def group(start, parts, end):
        line = ", ".join(parts)
        if len(line) <= 72 and "\n" not in line:
            return start + line + end
        return start + "\n" + indent(",\n".join(parts) + ",", "    ") + "\n" + end

    def expression(setting, record=None):
        if setting is config.algorithm:
            # AlgorithmDefinition is a module constant, not a class.
            namespace = setting.build_learner.__globals__
            for name, definition in namespace.items():
                if definition is setting:
                    return reference(namespace["__name__"], name)
            record = None
        if isinstance(setting, type) or callable(setting):
            if setting.__module__ == CONFIG_MODULE_NAME or "<" in setting.__qualname__:
                raise TypeError("Define custom classes and functions in an importable project module.")
            return reference(setting.__module__, setting.__qualname__)
        if is_dataclass(setting):
            arguments = [
                f"{field.name}=" + expression(getattr(setting, field.name), (record or {}).get(field.name))
                for field in fields(setting) if field.init
            ]
            return group(expression(type(setting)) + "(", arguments, ")")
        if isinstance(setting, dict):
            return group("{", [
                f"{expression(key)}: " + expression(entry, (record or {}).get(key))
                for key, entry in setting.items()
            ], "}")
        if isinstance(record, ArtifactReference):
            # The run already stores large arrays and fleets in lossless files.
            path = record["__sageflex_artifact__"]["path"]
            imports.add("from pathlib import Path")
            file = f"Path(__file__).parent / {path!r}"
            if isinstance(setting, (tuple, list)):
                imports.update(("import gzip", "import json"))
                rows = f"[json.loads(line) for line in gzip.open({file}, 'rt', encoding='utf-8')]"
                return f"tuple({rows})" if isinstance(setting, tuple) else rows
        if isinstance(setting, (np.ndarray, jax.Array)):
            if isinstance(record, ArtifactReference):
                imports.add("import numpy")
                array = f"numpy.load({file}, allow_pickle=False)"
            else:
                array = f"{reference('numpy', 'array')}({setting.tolist()!r}, dtype={str(setting.dtype)!r})"
                if not setting.size:
                    array += f".reshape({setting.shape!r})"
            if isinstance(setting, np.ndarray):
                return array
            if setting.weak_type:
                # Python scalars create weak arrays. A list or NumPy input
                # alone would change JAX type promotion after reload.
                zero = setting.dtype.type(0).item()
                return f"{reference('jax.lax', 'full')}({setting.shape!r}, {zero!r}).at[...].set({array})"
            return f"{reference('jax.numpy', 'asarray')}({array})"
        if isinstance(setting, (tuple, list)):
            elements = [
                expression(entry, record[i] if record is not None else None)
                for i, entry in enumerate(setting)
            ]
            if isinstance(setting, list):
                return group("[", elements, "]")
            if len(elements) == 1:
                return f"({elements[0]},)"
            return group("(", elements, ")")
        if isinstance(setting, np.generic):
            return f"{reference('numpy', type(setting).__name__)}({setting.item()!r})"
        if isinstance(setting, np.dtype):
            return f"{reference('numpy', 'dtype')}({setting.str!r})"
        if isinstance(setting, Path):
            return f"{reference('pathlib', 'Path')}({setting.as_posix()!r})"
        return repr(setting)

    arguments = [
        f"{field.name}=" + expression(getattr(config, field.name), resolved.get(field.name))
        for field in fields(config)
        if field.init and (field.name == "algorithm" or field.metadata.get("artifact", True))
    ]
    body = group("dict(", arguments, ")")
    return "\n".join(sorted(imports)) + "\n\nconfig = " + body + "\n"
