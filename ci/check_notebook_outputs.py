"""Validate and deliberately update source-controlled tutorial outputs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import re
from pathlib import Path
from typing import Any

import nbformat


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPOSITORY_ROOT / "docs"
NOTEBOOKS = sorted(
    path for section in ("tutorials", "how-to")
    for path in (DOCS / section).glob("*.ipynb")
)

NOTEBOOKS.append(REPOSITORY_ROOT / "demonstration_projects/ev_charging/visualisation/plot.ipynb")

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TEMPORARY_REPOSITORY_ROOT = re.compile(
    r"/(?:private/)?tmp/sageflex-[^/\s'\"<>]+/repo"
)
_TEMPORARY_ROOT = re.compile(r"/(?:private/)?tmp/sageflex-[^/\s'\"<>]+")
_WINDOWS_TEMPORARY_ROOT = re.compile(
    r"[A-Za-z]:\\Users\\[^\\]+\\AppData\\Local\\Temp\\[^\s\\'\"<>]+"
)
_REPOSITORY_DATA_TEMP = re.compile(
    r"<repository>/data/sageflex-[^\s/'\"<>]+"
)
_MEMORY_ADDRESS = re.compile(r"0x[0-9a-fA-F]{6,}")

_DISCARDED_LINE_PREFIXES = (
    "WARNING:absl:Grain multiprocess worker profiling",
    "Compiling JAX Power Flow...",
    "Grid rollout animation saved to ",
    "Learning plot: ",
    "Figure: ",
)

_CELL_LINE_PREFIXES = {
    ("heterogeneous-agents.ipynb", 13): (
        "Setting:", "Training completed:", "Completed updates:", "Run directory:",
    ),
    ("train-with-hedge.ipynb", 14): (
        "JIT compilation and warm-up:", "Validation |", "Training completed:",
        "Run directory:", "Completed updates:",
    ),
}


def _code_fingerprint(notebook: Any) -> str:
    """Identify exactly the executable source that produced stored output."""
    code_cells = [
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    ]
    payload = "\0".join(code_cells).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sanitise_text(text: str, notebook_name: str, cell_index: int) -> str:
    text = _ANSI_ESCAPE.sub("", text)
    text = text.replace(str(REPOSITORY_ROOT), "<repository>")
    text = _REPOSITORY_DATA_TEMP.sub("<temporary-data>", text)
    text = _TEMPORARY_REPOSITORY_ROOT.sub("<repository>", text)
    text = _TEMPORARY_ROOT.sub("<temporary-directory>", text)
    text = _WINDOWS_TEMPORARY_ROOT.sub("<temporary-directory>", text)
    text = _MEMORY_ADDRESS.sub("<memory-address>", text)

    retained_lines = []
    allowed_prefixes = _CELL_LINE_PREFIXES.get((notebook_name, cell_index))
    for line in text.splitlines():
        if line.startswith(_DISCARDED_LINE_PREFIXES):
            continue
        if allowed_prefixes is not None and not line.startswith(allowed_prefixes):
            continue
        retained_lines.append(line.rstrip())
    if not retained_lines:
        return ""
    return "\n".join(retained_lines) + "\n"


def _sanitise_outputs(
    outputs: list[Any], notebook_name: str, cell_index: int
) -> list[Any]:
    sanitised = []
    for notebook_output in copy.deepcopy(outputs):
        if notebook_output.get("output_type") == "error":
            raise ValueError(f"Execution failed in {notebook_name} cell {cell_index}.")
        if notebook_output.get("name") == "stderr" and "FutureWarning:" in notebook_output.text:
            continue
        if "text" in notebook_output:
            notebook_output["text"] = _sanitise_text(
                notebook_output["text"], notebook_name, cell_index
            )
        for mime_type, payload in notebook_output.get("data", {}).items():
            if mime_type.startswith("image/"):
                continue
            if isinstance(payload, str):
                notebook_output["data"][mime_type] = _sanitise_text(
                    payload, notebook_name, cell_index
                )
        if (
            notebook_output.get("output_type") == "stream"
            and not notebook_output.get("text", "").strip()
        ):
            continue
        sanitised.append(notebook_output)
    return sanitised


def update_outputs(executed_root: Path) -> None:
    """Copy only declared, sanitised outputs from freshly executed notebooks."""
    for source_path in NOTEBOOKS:
        notebook_name = source_path.name
        executed_path = executed_root / notebook_name
        if not executed_path.is_file():
            continue
        source_notebook = nbformat.read(source_path, as_version=4)
        executed_notebook = nbformat.read(executed_path, as_version=4)
        if len(source_notebook.cells) != len(executed_notebook.cells):
            raise ValueError(f"Cell count changed while executing {notebook_name}.")

        for cell_index, (source_cell, executed_cell) in enumerate(
            zip(source_notebook.cells, executed_notebook.cells, strict=True)
        ):
            if source_cell.cell_type != executed_cell.cell_type:
                raise ValueError(f"Cell type changed in {notebook_name}.")
            if source_cell.cell_type != "code":
                continue
            if source_cell.source != executed_cell.source:
                raise ValueError(
                    f"Cell {cell_index} source changed while executing "
                    f"{notebook_name}."
                )
            source_cell.execution_count = executed_cell.execution_count
            source_cell.outputs = (
                _sanitise_outputs(
                    executed_cell.outputs, notebook_name, cell_index
                )
                if 'keep-output' in source_cell.metadata.get('tags', ())
                else []
            )
        source_notebook.metadata.setdefault("sageflex", {})[
            "curated_output_code_sha256"
        ] = _code_fingerprint(source_notebook)
        nbformat.write(source_notebook, source_path)


def check_outputs() -> None:
    """Require the deliberate output cells and reject machine-local residue."""
    failures: list[str] = []
    for notebook_path in NOTEBOOKS:
        notebook_name = notebook_path.name
        notebook = nbformat.read(notebook_path, as_version=4)
        has_png = False
        has_gif = False
        recorded_fingerprint = notebook.metadata.get("sageflex", {}).get(
            "curated_output_code_sha256"
        )
        current_fingerprint = _code_fingerprint(notebook)
        if recorded_fingerprint != current_fingerprint:
            failures.append(
                f"{notebook_name} code changed after its output was captured."
            )
        for cell_index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            outputs = cell.get("outputs", [])
            if type(cell.get("execution_count")) is not int:
                failures.append(
                    f"{notebook_name} cell {cell_index} has no execution count."
                )
            keep = "keep-output" in cell.metadata.get("tags", ())
            if keep and not outputs:
                failures.append(
                    f"{notebook_name} cell {cell_index} lost its curated output."
                )
            if not keep and outputs:
                failures.append(
                    f"{notebook_name} cell {cell_index} has uncurated output."
                )
            text_payloads: list[str] = []
            for output in outputs:
                if "text" in output:
                    text_payloads.append(str(output["text"]))
                for mime_type, payload in output.get("data", {}).items():
                    if not mime_type.startswith("image/"):
                        text_payloads.append(str(payload))
            output_text = "\n".join(text_payloads)
            for forbidden in (
                "/home/",
                "/Users/",
                "/tmp/sageflex",
                "C:\\Users\\",
                "\\x1b[",
            ):
                if forbidden in output_text:
                    failures.append(
                        f"{notebook_name} cell {cell_index} contains "
                        f"machine-local output {forbidden!r}."
                    )
            if _MEMORY_ADDRESS.search(output_text):
                failures.append(
                    f"{notebook_name} cell {cell_index} contains a memory address."
                )
            has_png = has_png or any(
                "image/png" in output.get("data", {}) for output in outputs
            )
            has_gif = has_gif or any("image/gif" in output.get("data", {}) for output in outputs)
        if notebook_name.startswith("2_") and not has_gif:
            failures.append(f"{notebook_name} lost its dispatch animation.")
        if notebook_name == "5_standalone_power_flow.ipynb":
            if has_png or has_gif:
                failures.append(f"{notebook_name} should contain only numeric results.")
        elif notebook_name != "device-meter-network.ipynb" and not has_png:
            failures.append(f"{notebook_name} lost its curated figure output.")

    if failures:
        raise SystemExit("Notebook output check failed:\n" + "\n".join(failures))
    print(
        "Curated notebook outputs: PASSED "
        f"({len(NOTEBOOKS)} notebooks)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check or update curated SAGEflex tutorial outputs."
    )
    parser.add_argument(
        "--update-from",
        type=Path,
        help="Directory containing freshly executed notebooks.",
    )
    args = parser.parse_args()
    if args.update_from is not None:
        update_outputs(args.update_from.resolve())
    check_outputs()


if __name__ == "__main__":
    main()
