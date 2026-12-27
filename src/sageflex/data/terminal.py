"""Rich terminal presentation for profile verification."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text


_LOGO = "\n".join(
    (
        "  _____    _    ____ _____ ____ _",
        " / ___/   / \\  / ___| ____|  _| | _____  __",
        " \\___ \\  / _ \\| |  _|  _| | |_| |/ _ \\ \\/ /",
        "  ___) |/ ___ \\ |_| | |___|  _| |  __/>  <",
        " /____//_/   \\_\\____|_____|_| |_|\\___/_/\\_\\",
    )
)


class DataTerminalUI:
    """Terminal output for profile verification."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False)
        self._header_shown = False

    @classmethod
    def for_current_terminal(cls) -> DataTerminalUI | None:
        """Return a rich UI only for a real interactive terminal."""
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return None
        return cls()

    def show_header(self, subtitle: str) -> None:
        if self._header_shown:
            return
        self._header_shown = True
        self.console.print(Text(_LOGO, style="bold cyan"))
        self.console.print(
            Panel.fit(
                Text(subtitle, style="bold white"),
                border_style="bright_black",
                padding=(0, 2),
            )
        )
    def section(self, number: int, title: str, description: str = "") -> None:
        self.console.print()
        self.console.print(
            Rule(
                f"[bold cyan] {number} [/bold cyan] [bold]{title}[/bold]",
                style="bright_black",
                align="left",
            )
        )
        if description:
            self.console.print(description, style="dim")

    def print(self, message: str) -> None:
        self.console.print(message, markup=False)

    def verification_failed(self, message: str) -> None:
        self.console.print(
            Panel(
                Group(
                    Text(
                        "✗  VERIFICATION FAILED",
                        style="bold red",
                        justify="center",
                    ),
                    Text(""),
                    Text(message),
                ),
                border_style="red",
                padding=(1, 2),
            )
        )

    def verification_summary(
        self,
        dataset_root: Path,
        certificate: Mapping[str, Any],
    ) -> None:
        self.console.print(
            Panel(
                Text(
                    "✓  VERIFICATION PASSED",
                    style="bold green",
                    justify="center",
                ),
                border_style="green",
                padding=(1, 2),
            )
        )
        table = Table(box=None, show_header=True, header_style="bold bright_black")
        table.add_column("Group", style="bold")
        table.add_column("Owner")
        table.add_column("Unique IDs", justify="right")
        table.add_column("Supported assignment")
        for name, report in certificate["groups"].items():
            table.add_row(
                name,
                report["owner"],
                str(report["source_count"]),
                f"shared · replacement · unique≤{report['source_count']}",
            )
        interval = certificate["time_axis"]["interval_seconds"] / 60
        summary = Text(
            f"{certificate['time_axis']['num_steps']} steps · "
            f"{interval:g} min resolution"
        )

        self.console.print(
            Panel(
                Group(summary, Text(""), table),
                title="Verified package",
                title_align="left",
                border_style="green",
            )
        )
        self.console.print(
            Text("Certificate  ", style="dim"),
            str(dataset_root / "verification.json"),
        )
