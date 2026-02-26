"""
orchestrator.py — Core pipeline management and conversation loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import threading
from typing import TYPE_CHECKING, Any

from stages.base import PipelineStage, PipelineState
from stages.capture import AudioCapture
from stages.llm import LLMClient
from stages.playback import AudioPlayback
from stages.stt import SpeechToText
from stages.tts import TextToSpeech
from stages.vad import VADProcessor
from ui.terminal import TerminalUI

if TYPE_CHECKING:
    import numpy as np

    from config import AppConfig

logger = logging.getLogger(__name__)


class VoiceAIPipeline:
    """
    Wires all stages together and manages the conversation lifecycle.

    Example
    -------
    >>> pipeline = VoiceAIPipeline(config)
    >>> await pipeline.run()
    """

    __slots__ = (
        "_cfg",
        "_state",
        "_ui",
        "_interrupt",
        "_audio_q",
        "_speech_q",
        "_text_q",
        "_sentence_q",
        "_playback_q",
        "_capture",
        "_vad",
        "_stt",
        "_llm",
        "_tts",
        "_playback",
        "_conversation_monitor",
        "_mlx_gpu_lock",
    )

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config
        self._state = PipelineState.INITIALIZING
        self._ui = TerminalUI()

        # Inter-stage queues
        q_size = self._cfg.audio_queue_size
        self._audio_q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=q_size)
        self._speech_q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=10)
        self._text_q: asyncio.Queue[str] = asyncio.Queue(maxsize=10)
        self._sentence_q: asyncio.Queue[str] = asyncio.Queue(maxsize=20)
        self._playback_q: asyncio.Queue[np.ndarray | None] = asyncio.Queue(
            maxsize=max(5, q_size // 4)
        )

        # Shared interrupt event for barge-in
        self._interrupt = threading.Event()

        # Stages
        self._capture: AudioCapture | None = None
        self._vad: VADProcessor | None = None
        self._stt: SpeechToText | None = None
        self._llm: LLMClient | None = None
        self._tts: TextToSpeech | None = None
        self._playback: AudioPlayback | None = None

        self._conversation_monitor: asyncio.Task | None = None

        # Shared lock to serialize MLX Metal GPU access between STT and TTS.
        # Both use MLX on the same Metal command buffer; concurrent access
        # from different threads causes GPU assertion failures.
        self._mlx_gpu_lock = threading.Lock()

    def _init_stages(self) -> None:
        """Instantiate all pipeline stages."""
        loop = asyncio.get_event_loop()

        self._capture = AudioCapture(
            config=self._cfg.audio,
            out_queue=self._audio_q,
            loop=loop,
        )

        self._vad = VADProcessor(
            audio_config=self._cfg.audio,
            vad_config=self._cfg.vad,
            in_queue=self._audio_q,
            out_queue=self._speech_q,
            interrupt_event=self._interrupt,
            on_audio_level_callback=self._ui.update_audio_level,
        )

        def _on_stt_echo():
            # If the user "interrupted" but it was just an echo, tell VAD to be less sensitive
            if self._vad and self._interrupt.is_set():
                self._vad.report_false_barge_in()
                # Clear the interrupt so the UI and state-machine resume normal operation
                self._interrupt.clear()

        self._stt = SpeechToText(
            audio_config=self._cfg.audio,
            stt_config=self._cfg.stt,
            in_queue=self._speech_q,
            out_queue=self._text_q,
            mlx_lock=self._mlx_gpu_lock,
            on_echo_callback=_on_stt_echo,
            get_last_ai_text_callback=self.get_last_ai_utterance,
            on_text_produced_callback=self._vad.debounce,
        )

        self._llm = LLMClient(
            config=self._cfg.llm,
            in_queue=self._text_q,
            out_queue=self._sentence_q,
            interrupt_event=self._interrupt,
            on_sentence_callback=lambda text: self._stt.set_last_ai_text(text)
            if self._stt
            else None,
        )

        self._tts = TextToSpeech(
            config=self._cfg.tts,
            in_queue=self._sentence_q,
            out_queue=self._playback_q,
            interrupt_event=self._interrupt,
            mlx_lock=self._mlx_gpu_lock,
        )

        def _on_pb_start():
            if self._vad:
                self._vad.set_playback_active(True)
            if self._llm:
                self._llm.set_playback_active(True)

        def _on_pb_end():
            if self._vad:
                self._vad.set_playback_active(False)
            if self._llm:
                self._llm.set_playback_active(False)

        self._playback = AudioPlayback(
            audio_config=self._cfg.audio,
            tts_config=self._cfg.tts,
            in_queue=self._playback_q,
            interrupt_event=self._interrupt,
            on_playback_start=_on_pb_start,
            on_playback_end=_on_pb_end,
        )

    async def _warmup(self) -> None:
        """Pre-load models and run dummy inference.

        Raises
        ------
        RuntimeError
            If a critical stage (STT or TTS) fails to load its model.
            The pipeline cannot function without these stages.
        """
        self._set_state(PipelineState.WARMING_UP)

        if not self._cfg.pipeline.warmup_on_start:
            self._ui.info("Skipping warm-up (disabled in config)")
            return

        self._ui.info("Loading models …")
        loop = asyncio.get_event_loop()

        # ── Critical stage loads — fail fast ────────────────────────
        if self._stt:
            try:
                await loop.run_in_executor(None, self._stt.load_model)
                self._ui.info("✓ Whisper STT loaded")
            except Exception as exc:
                self._ui.error(f"✗ STT model failed to load: {exc}")
                raise RuntimeError(
                    f"Critical stage 'STT' failed to initialize: {exc}. "
                    f"Check that the model '{self._cfg.stt.model_size}' is accessible."
                ) from exc

        if self._tts:
            try:
                await loop.run_in_executor(None, self._tts.load_model)
                self._ui.info("✓ Kokoro TTS loaded")
            except Exception as exc:
                self._ui.error(f"✗ TTS model failed to load: {exc}")
                raise RuntimeError(
                    f"Critical stage 'TTS' failed to initialize: {exc}. "
                    f"Check that the TTS backend '{self._cfg.tts.backend}' is installed."
                ) from exc

        # ── Non-critical warm-up inference — best-effort ────────────
        self._ui.info("Running warm-up inference …")
        try:
            if self._stt:
                await loop.run_in_executor(None, self._stt.warmup)
                self._ui.info("✓ STT warm-up complete")
        except Exception as exc:
            logger.warning("STT warm-up failed (non-fatal): %s", exc)
            self._ui.info("⚠ STT warm-up skipped")

        try:
            if self._tts:
                await loop.run_in_executor(None, self._tts.warmup)
                self._ui.info("✓ TTS warm-up complete")
        except Exception as exc:
            logger.warning("TTS warm-up failed (non-fatal): %s", exc)
            self._ui.info("⚠ TTS warm-up skipped")

    async def run(self) -> None:
        """Start the pipeline and wait for signals."""
        self._ui.init({
            "model": self._cfg.llm.model,
            "stt": self._cfg.stt.model_size,
            "tts": self._cfg.tts.voice
        })

        with self._ui:
            # Summary (now handled by dashboard, but logging for posterity)
            logger.info("LLM model:  %s", self._cfg.llm.model)
            self._ui.info(f"LLM model:  {self._cfg.llm.model}")
            self._ui.info(f"STT model:  {self._cfg.stt.model_size}")
            self._ui.info(f"TTS voice:  {self._cfg.tts.voice}")
            self._ui.info(f"Sample rate: {self._cfg.audio.sample_rate} Hz")
            self._ui.info(f"TTS rate:   {self._cfg.tts.output_sample_rate} Hz")
            self._ui.info("")

            self._init_stages()
            await self._warmup()

            self._ui.info("")
            self._ui.info("Starting pipeline stages …")

            stages: list[PipelineStage | None] = [
                self._capture,
                self._vad,
                self._stt,
                self._llm,
                self._tts,
                self._playback,
            ]
            for stage in stages:
                if stage:
                    await stage.start()

            self._set_state(PipelineState.LISTENING)
            self._ui.info("")
            self._ui.status(PipelineState.LISTENING, "Ready — speak now!")

            self._conversation_monitor = asyncio.create_task(
                self._monitor_conversation(), name="monitor"
            )

            # Shutdown handling
            shutdown_event = asyncio.Event()

            def _on_signal():
                self._ui.info("\nShutdown signal received …")
                shutdown_event.set()

            loop = asyncio.get_event_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError):
                    loop.add_signal_handler(sig, _on_signal)

            await shutdown_event.wait()
            await self._shutdown()

    async def _shutdown(self) -> None:
        """Graceful shutdown sequence."""
        self._set_state(PipelineState.SHUTTING_DOWN)
        self._ui.status(PipelineState.SHUTTING_DOWN)

        if self._conversation_monitor:
            self._conversation_monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._conversation_monitor

        # Stop mic capture FIRST to prevent feeding audio into dying stages
        if self._capture:
            try:
                await asyncio.wait_for(self._capture.stop(), timeout=1.0)
            except Exception as exc:
                logger.warning("Error stopping capture: %s", exc)

        # Stop remaining stages downstream to upstream
        stages: list[PipelineStage | None] = [
            self._playback,
            self._tts,
            self._llm,
            self._stt,
            self._vad,
        ]
        for stage in stages:
            if stage:
                try:
                    await asyncio.wait_for(stage.stop(), timeout=1.5)
                except Exception as exc:
                    logger.warning(
                        "Error stopping stage %s: %s", type(stage).__name__, exc
                    )

        # Drain queues
        queues: list[asyncio.Queue[Any]] = [
            self._audio_q,
            self._speech_q,
            self._text_q,
            self._sentence_q,
            self._playback_q,
        ]
        for q in queues:
            while not q.empty():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()

        self._ui.info("Pipeline shut down cleanly. Goodbye! 👋")

    async def _monitor_conversation(self) -> None:
        """Watch for state changes and update UI."""
        last_interrupt = False
        while True:
            await asyncio.sleep(0.1)

            # Barge-in detect
            if self._interrupt.is_set() and not last_interrupt:
                self._set_state(PipelineState.INTERRUPTED)
                self._ui.status(PipelineState.INTERRUPTED, "User interrupted AI")
                last_interrupt = True
            elif not self._interrupt.is_set() and last_interrupt:
                self._set_state(PipelineState.LISTENING)
                self._ui.status(PipelineState.LISTENING)
                last_interrupt = False

            # Playback detect
            if self._playback and self._playback.is_playing:
                if self._state not in (
                    PipelineState.SPEAKING,
                    PipelineState.INTERRUPTED,
                ):
                    self._set_state(PipelineState.SPEAKING)
            elif self._state == PipelineState.SPEAKING:
                self._set_state(PipelineState.LISTENING)
                self._ui.status(PipelineState.LISTENING)

    def _set_state(self, state: PipelineState) -> None:
        if self._state != state:
            self._state = state
            logger.debug("Pipeline state: %s", state.name)

    def get_last_ai_utterance(self) -> str | None:
        """Helper for STT to check for echo."""
        if self._llm:
            history = self._llm.history
            for msg in reversed(history):
                if msg.role == "assistant":
                    return msg.content
        return None
