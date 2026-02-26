"""
terminal.py — Rich-powered terminal user interface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console

    from stages.base import PipelineState


class TerminalUI:
    """Rich-powered terminal UI with live status updates."""

    __slots__ = ("_console",)

    def __init__(self) -> None:
        self._console: Console | None = None

    def init(self) -> None:
        try:
            from rich.console import Console

            self._console = Console()
        except ImportError:
            pass

    def banner(self) -> None:
        if not self._console:
            print("\n🎙️  Real-Time Voice AI — Local Dev Tool")
            print("=" * 50)
            print("Speak into your microphone. Press Ctrl+C to quit.\n")
            return

        from rich.panel import Panel
        from rich.text import Text

        banner_text = Text()
        banner_text.append("🎙️  Real-Time Voice AI", style="bold cyan")
        banner_text.append(" — Local Dev Tool\n", style="dim")
        banner_text.append(
            "Speak into your microphone. Press Ctrl+C to quit.",
            style="italic",
        )

        self._console.print(
            Panel(
                banner_text,
                border_style="bright_blue",
                padding=(1, 2),
            )
        )

    def status(self, state: PipelineState, detail: str = "") -> None:
        icons = {
            "INITIALIZING": "⚙️",
            "WARMING_UP": "🔥",
            "LISTENING": "👂",
            "PROCESSING": "🧠",
            "SPEAKING": "🔊",
            "INTERRUPTED": "⚡",
            "SHUTTING_DOWN": "👋",
        }
        # We use .name to handle the enum if it's passed or just a string
        state_name = state.name if hasattr(state, "name") else str(state)
        icon = icons.get(state_name, "•")
        msg = f"  {icon}  {state_name}"
        if detail:
            msg += f"  │  {detail}"

        if self._console:
            from rich.text import Text

            t = Text(msg)
            self._console.print(t, highlight=False)
        else:
            print(msg)

    def user_said(self, text: str) -> None:
        if self._console:
            self._console.print(f"  [bold green]You:[/]  {text}")
        else:
            print(f"  You:  {text}")

    def ai_said(self, text: str) -> None:
        if self._console:
            self._console.print(f"  [bold blue]AI:[/]   {text}")
        else:
            print(f"  AI:   {text}")

    def metric(self, label: str, value: str) -> None:
        if self._console:
            self._console.print(f"  [dim]  ⏱  {label}: {value}[/]", highlight=False)
        else:
            print(f"    ⏱  {label}: {value}")

    def error(self, msg: str) -> None:
        if self._console:
            self._console.print(f"  [bold red]ERROR:[/] {msg}")
        else:
            print(f"  ERROR: {msg}")

    def info(self, msg: str) -> None:
        if self._console:
            self._console.print(f"  [dim]{msg}[/]")
        else:
            print(f"  {msg}")
