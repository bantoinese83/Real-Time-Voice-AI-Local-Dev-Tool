"""
terminal.py — Rich-powered dashboard for the Real-Time Voice AI.

Features:
- Fixed layout with Header, Body (Transcript + Stats), and Footer (Status + Meter).
- Live updates for audio levels and pipeline state.
- Scroll-back history for the conversation.
"""

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING, Any

from stages.base import PipelineState

if TYPE_CHECKING:
    from rich.console import Console
    from rich.live import Live


class TerminalUI:
    """Rich-powered dashboard for real-time voice interaction."""

    def __init__(self) -> None:
        self._console: Console | None = None
        self._live: Live | None = None
        
        # UI State
        self._state = PipelineState.INITIALIZING
        self._detail = "Starting up..."
        self._history = deque(maxlen=20)  # Keep last 20 messages
        self._logs = deque(maxlen=30)     # Keep last 30 system logs
        self._metrics: dict[str, str] = {}
        self._audio_level = 0.0
        self._start_time = time.monotonic()
        self._config_info: dict[str, str] = {}
        self._last_render_time = 0.0

    def init(self, config_info: dict[str, str] | None = None) -> None:
        """Initialize the Rich console and setup the live display."""
        if config_info:
            self._config_info = config_info
            
        try:
            from rich.console import Console
            from rich.live import Live
            from rich.theme import Theme

            custom_theme = Theme({
                "user": "bold #00ff7f",  # Spring Green
                "ai": "bold #1e90ff",    # Dodger Blue
                "metric": "dim cyan",
                "status.listening": "bold green",
                "status.processing": "bold yellow",
                "status.speaking": "bold blue",
                "status.interrupted": "bold red",
            })

            self._console = Console(theme=custom_theme)
            self._live = Live(
                self._render(), 
                console=self._console, 
                refresh_per_second=10, 
                transient=True,  # Clean up on exit
                screen=True      # Full screen mode to prevent scrolling artifacts
            )
            
            # Hook into python logging
            self._setup_logging()
        except ImportError:
            self._console = None
            self._live = None

    def __enter__(self) -> TerminalUI:
        if self._live:
            self._live.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._live:
            self._live.stop()
        if self._console:
            self._console.clear()

    def _setup_logging(self) -> None:
        """Redirect standard logging to the UI log panel and silence terminal output."""
        import logging
        
        root = logging.getLogger()
        
        # Remove existing stream handlers that would break our layout
        for h in root.handlers[:]:
            if isinstance(h, logging.StreamHandler):
                root.removeHandler(h)

        class UIHandler(logging.Handler):
            def __init__(self, ui: TerminalUI):
                super().__init__()
                self.ui = ui
            
            def emit(self, record):
                msg = self.format(record)
                self.ui.info(msg)

        handler = UIHandler(self)
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        root.addHandler(handler)
        root.propagate = False

    def _render(self) -> Any:
        """Compose the full dashboard layout."""
        from rich.layout import Layout
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.columns import Columns
        from rich.align import Align
        
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body", ratio=3),
            Layout(name="logs", ratio=1),
            Layout(name="footer", size=3),
        )
        
        # --- Header ---
        header_table = Table.grid(expand=True)
        header_table.add_column(justify="left", ratio=1)
        header_table.add_column(justify="right", ratio=1)
        
        title = Text.assemble(
            ("🎙️  Real-Time Voice AI", "bold bright_blue"),
            ("  v1.2", "dim")
        )
        
        runtime = time.monotonic() - self._start_time
        info = f"[dim]Uptime: {runtime:.1f}s | LLM: {self._config_info.get('model', 'N/A')}[/]"
        
        header_table.add_row(title, info)
        layout["header"].update(Panel(header_table, style="blue", border_style="blue"))
        
        # --- Body ---
        layout["body"].split_row(
            Layout(name="transcript", ratio=2),
            Layout(name="stats", ratio=1),
        )
        
        # Transcript View
        transcript_grid = Table.grid(expand=True, padding=(0, 1))
        for role, text in self._history:
            if role == "You":
                style, icon = "user", "👤"
            elif role == "AI":
                style, icon = "ai", "🤖"
            else:
                style, icon = "bold red", "⚠️"
            
            transcript_grid.add_row(f"[{style}]{icon} {role}:[/] {text}")
            
        layout["transcript"].update(Panel(transcript_grid, title="Conversation History", border_style="dim"))
        
        # Stats Panel
        stats_table = Table.grid(expand=True, padding=(0, 1))
        stats_table.add_column(style="metric")
        stats_table.add_column(justify="right")
        
        for label, val in self._metrics.items():
            stats_table.add_row(label, val)
            
        layout["stats"].update(Panel(stats_table, title="Latency & Engine", border_style="dim"))
        
        # --- Logs ---
        log_text = Text()
        for log in self._logs:
            log_text.append(f"• {log}\n", "dim")
        layout["logs"].update(Panel(log_text, title="System Logs", border_style="dim"))
        
        # --- Footer ---
        footer_cols = []
        
        # VAD / Status
        state_name = self._state.name if hasattr(self._state, "name") else str(self._state)
        state_color = {
            "LISTENING": "green",
            "PROCESSING": "yellow",
            "SPEAKING": "blue",
            "INTERRUPTED": "red",
            "WARMING_UP": "magenta",
        }.get(state_name, "white")
        
        status_text = Text.assemble(
            ("⬤ ", state_color),
            (f"{state_name}", f"bold {state_color}"),
            (f"  |  {self._detail}" if self._detail else "")
        )
        footer_cols.append(status_text)
        
        # Volume Meter
        meter_width = 30
        filled = int(self._audio_level * meter_width * 5)  # Scaled for visibility
        filled = min(meter_width, filled)
        meter = "[" + "━" * filled + " " * (meter_width - filled) + "]"
        meter_color = "green" if self._audio_level < 0.1 else ("yellow" if self._audio_level < 0.2 else "red")
        
        footer_cols.append(Align.right(Text(f"Mic: {meter} {self._audio_level:.4f}", style=meter_color)))
        
        layout["footer"].update(Panel(Columns(footer_cols, expand=True), border_style="bright_blue"))
        
        return layout

    def refresh(self) -> None:
        """Trigger a UI re-render, with rate limiting."""
        now = time.monotonic()
        # Cap refreshes to 15fps to avoid CPU spike on high-freq VAD updates
        if self._live and (now - self._last_render_time) > 0.06:
            self._live.update(self._render())
            self._last_render_time = now

    def banner(self) -> None:
        """No-op in Dashboard mode, but kept for compatibility."""
        pass

    def status(self, state: PipelineState, detail: str = "") -> None:
        self._state = state
        self._detail = detail
        if not self._live:
            # Fallback for simple print
            icon = "•"
            state_name = state.name if hasattr(state, "name") else str(state)
            msg = f"  {icon}  {state_name}  │  {detail}"
            print(msg)
        else:
            self.refresh()

    def update_audio_level(self, level: float) -> None:
        # Smooth the levels slightly for the UI
        alpha = 0.3
        self._audio_level = (1.0 - alpha) * self._audio_level + alpha * level
        self.refresh()

    def user_said(self, text: str) -> None:
        # Remove "User murmured:" or similar if needed, or just append
        self._history.append(("You", text))
        self.refresh()

    def ai_said(self, text: str) -> None:
        self._history.append(("AI", text))
        self.refresh()

    def metric(self, label: str, value: str) -> None:
        self._metrics[label] = value
        self.refresh()

    def error(self, msg: str) -> None:
        self._history.append(("ERROR", msg))
        if self._console and not self._live:
            self._console.print(f"[bold red]ERROR:[/] {msg}")
        self.refresh()

    def info(self, msg: str) -> None:
        clean_msg = str(msg).strip()
        if not clean_msg:
            return
            
        self._logs.append(clean_msg)
        if not self._live:
            if self._console:
                self._console.print(f"[dim]{clean_msg}[/]")
            else:
                print(clean_msg)
        else:
            self.refresh()

    def clear(self) -> None:
        """Reset the UI state."""
        self._history.clear()
        self._metrics.clear()
        self.refresh()
