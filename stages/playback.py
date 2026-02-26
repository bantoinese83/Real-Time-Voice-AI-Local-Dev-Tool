"""
playback.py — Audio playback + barge-in interrupt stage.

Maintains a queue of synthesised audio chunks (numpy int16 arrays).
Plays them back sequentially through the system speakers using
sounddevice. Supports immediate flush on barge-in.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import sounddevice as sd  # type: ignore

from stages.base import PipelineStage

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from config import AudioConfig, TTSConfig

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────────────
_SCALE_INT16_TO_F32: float = 1.0 / 32768.0


class AudioPlayback(PipelineStage):
    """
    Async audio playback with barge-in support.

    Pulls np.ndarray chunks from the queue and plays them via
    sounddevice. A ``None`` sentinel marks end-of-response.
    """

    __slots__ = (
        "_audio_cfg",
        "_tts_cfg",
        "_in_q",
        "_interrupt",
        "_on_start",
        "_on_end",
        "_task",
        "_is_playing",
        "_executor",
    )

    def __init__(
        self,
        audio_config: AudioConfig,
        tts_config: TTSConfig,
        in_queue: asyncio.Queue[np.ndarray | None],
        interrupt_event: threading.Event,
        on_playback_start: Callable[[], None] | None = None,
        on_playback_end: Callable[[], None] | None = None,
    ) -> None:
        self._audio_cfg = audio_config
        self._tts_cfg = tts_config
        self._in_q = in_queue
        self._interrupt = interrupt_event
        self._on_start = on_playback_start
        self._on_end = on_playback_end
        self._task: asyncio.Task | None = None
        self._is_playing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="play")

    # ── Lifecycle ───────────────────────────────────────────────────────
    async def start(self) -> None:
        """Start the playback consumer loop."""
        self._task = asyncio.create_task(self._run(), name="playback-loop")
        logger.info("Audio playback started")

    async def stop(self) -> None:
        """Shutdown executor and stop playback."""
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._executor.shutdown(wait=False, cancel_futures=True)
        with contextlib.suppress(Exception):
            sd.stop()
        logger.info("Audio playback stopped")

    @property
    def is_playing(self) -> bool:
        """Return True if audio is currently being pushed to speakers."""
        return self._is_playing

    # ── Core playback loop ──────────────────────────────────────────────
    async def _run(self) -> None:
        """Pull audio chunks and play them sequentially."""
        loop = asyncio.get_event_loop()

        while True:
            chunk: np.ndarray | None = await self._in_q.get()

            # End-of-response sentinel
            if chunk is None:
                if self._is_playing:
                    self._is_playing = False
                    if self._on_end:
                        self._on_end()
                continue

            # Barge-in: discard the chunk and drain the queue
            if self._interrupt.is_set():
                self._flush_queue()
                if self._is_playing:
                    self._is_playing = False
                    if self._on_end:
                        self._on_end()
                continue

            # Start playback state
            if not self._is_playing:
                self._is_playing = True
                if self._on_start:
                    self._on_start()

            # Play the chunk (blocking in executor)
            try:
                await loop.run_in_executor(self._executor, self._play_chunk, chunk)
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    sd.stop()
                raise

            # Check for barge-in after playing
            if self._interrupt.is_set():
                with contextlib.suppress(Exception):
                    sd.stop()
                self._flush_queue()
                self._is_playing = False
                if self._on_end:
                    self._on_end()

    def _play_chunk(self, audio: np.ndarray) -> None:
        """Blocking playback of a single audio chunk."""
        if self._interrupt.is_set():
            return

        sample_rate = self._tts_cfg.output_sample_rate

        # Ensure correct shape for sounddevice
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)

        # Convert int16 to float32 for playback (optimized)
        audio_f32 = audio.astype(np.float32)
        np.multiply(audio_f32, _SCALE_INT16_TO_F32, out=audio_f32)

        try:

            sd.play(
                audio_f32,
                samplerate=sample_rate,
                device=self._audio_cfg.output_device,
                blocking=False,
            )

            # Efficient thread-blocking wait that can be interrupted instantly
            duration = len(audio_f32) / sample_rate
            if self._interrupt.wait(timeout=duration):
                sd.stop()
            else:
                sd.wait()
        except Exception as exc:
            logger.error("Playback error: %s", exc)

    def _flush_queue(self) -> None:
        """Discard all pending audio chunks from the input queue."""
        discarded = 0
        while not self._in_q.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._in_q.get_nowait()
                discarded += 1

        if discarded:
            logger.info("Flushed %d audio chunks (barge-in)", discarded)

        with contextlib.suppress(Exception):
            sd.stop()
