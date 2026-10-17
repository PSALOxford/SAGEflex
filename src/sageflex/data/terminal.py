"""Rich terminal presentation for profile-data setup and verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    """Concrete sequential UI used only by the two profile-data commands."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False)
        self._header_shown = False

    @classmethod
    def for_current_terminal(cls) -> DataTerminalUI | None:
        """Return a rich UI only for a real interactive terminal."""
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return None
        return cls()

    def show_header(self, subtitle: str, *, cancellable: bool) -> None:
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
        footer = "Research-grade energy environments"
        if cancellable:
            footer += " · Press Esc then Enter to cancel"
        self.console.print(Text(footer + "\n", style="dim"))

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

    def input(self, prompt: str) -> str:
        """Render one existing plain prompt and read its answer."""
        prompt = prompt.removesuffix("\n> ")
        lines = prompt.splitlines()
        self.console.print()
        self.console.print(lines[0], style="bold white")
        for line in lines[1:]:
            self.console.print(line, style="dim")
        return self.console.input("[bold cyan]› [/bold cyan]")

    def print(self, message: str) -> None:
        if message.startswith("ERROR: "):
            self.input_error(message.removeprefix("ERROR: "))
            return
        if message.startswith("Using bundled defaults for: "):
            line = Text("✓ ", style="green")
            line.append(message)
            self.console.print(line)
            return
        if message.startswith("Using config.data_path: "):
            line = Text("✓ ", style="green")
            line.append(message)
            self.console.print(line)
            return
        self.console.print(message, markup=False)

    def error(self, message: str) -> None:
        self._error_panel(message, title="Could not continue")

    def input_error(self, message: str) -> None:
        self._error_panel(message, title="Input not accepted")

    def _error_panel(self, message: str, *, title: str) -> None:
        self.console.print(
            Panel(
                Text(message),
                title=title,
                title_align="left",
                border_style="red",
            )
        )

    def warning(self, warnings: Sequence[str]) -> None:
        body = Text()
        for index, warning in enumerate(warnings):
            if index:
                body.append("\n")
            body.append("• ", style="bold yellow")
            body.append(warning)
        self.console.print(
            Panel(
                body,
                title="Bundled-data warning",
                title_align="left",
                border_style="yellow",
            )
        )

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

    def package_summary(
        self,
        destination: Path,
        plan: Mapping[str, Any],
        verification_command: str,
    ) -> None:
        table = Table(box=None, show_header=True, header_style="bold bright_black")
        table.add_column("Group", style="bold")
        table.add_column("Source")
        table.add_column("Trajectories", justify="right")
        table.add_column("Rows / trajectory", justify="right")
        for name, metadata in plan["groups"].items():
            if metadata["origin"] == "user":
                source = "custom template"
                trajectories = metadata["requested_source_count"]
                rows = metadata["required_steps_per_source"]
            else:
                source = "bundled default"
                trajectories = metadata["source_count"]
                rows = plan["episode_steps"] * plan["episode_count"]
            table.add_row(name, source, str(trajectories), str(rows))

        details = Text()
        details.append(f"{plan['interval_minutes']} min", style="bold")
        details.append(" resolution  ·  ")
        details.append(f"{plan['episode_hours']} h", style="bold")
        details.append(" per episode  ·  ")
        details.append(f"{plan['episode_count']}", style="bold")
        details.append(" episodes")

        self.console.print(
            Panel(
                Group(details, Text(""), table),
                title="Package created",
                title_align="left",
                border_style="green",
            )
        )
        self.console.print(Text("Location  ", style="dim"), str(destination))
        self.console.print(
            Text("Next      ", style="dim"),
            Text(verification_command, style="bold cyan"),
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
