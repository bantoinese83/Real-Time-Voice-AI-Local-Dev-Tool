"""
capture.py — Audio capture stage (microphone).

Captures streaming audio from the system's default microphone using
sounddevice and pushes it into an asyncio queue for VAD processing.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import sounddevice as sd  # type: ignore

from stages.base import PipelineStage

if TYPE_CHECKING:
    import asyncio

    from config import AudioConfig

logger = logging.getLogger(__name__)


class AudioCapture(PipelineStage):
    """
    Handles streaming audio capture from a hardware device.

    Attributes
    ----------
    _active : bool
        True if the microphone stream is currently running.
    """

    __slots__ = (
        "_cfg",
        "_out_q",
        "_loop",
        "_stream",
        "_active",
    )

    def __init__(
        self,
        config: AudioConfig,
        out_queue: asyncio.Queue[np.ndarray],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._cfg = config
        self._out_q = out_queue
        self._loop = loop

        self._stream: sd.InputStream | None = None
        self._active = False

    # ── Lifecycle ───────────────────────────────────────────────────────
    async def start(self) -> None:
        """Open the microphone stream and begin recording."""
        logger.info(
            "Starting mic capture: %d Hz, block=%d, device=%s",
            self._cfg.sample_rate,
            self._cfg.block_size,
            self._cfg.input_device or "default",
        )

        try:
            self._stream = sd.InputStream(
                samplerate=self._cfg.sample_rate,
                blocksize=self._cfg.block_size,
                device=self._cfg.input_device,
                dtype=np.int16,
                channels=1,
                callback=self._callback,
            )
            self._stream.start()
            self._active = True
            logger.info("Mic capture active")
        except Exception as exc:
            logger.error("Failed to start mic capture: %s", exc)
            raise

    async def stop(self) -> None:
        """Stop and close the microphone stream."""
        self._active = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Mic capture stopped")

    # ── Callback ────────────────────────────────────────────────────────
    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """
        PortAudio callback executed on a separate high-priority thread.
        Pushes audio frames to the async queue.
        """
        if status:
            logger.warning("Mic status warning: %s", status)

        if not self._active:
            return

        def _safe_put(data: np.ndarray) -> None:
            with contextlib.suppress(Exception):
                self._out_q.put_nowait(data)

        # Use call_soon_threadsafe to interact with the event loop
        # We MUST copy the data because PortAudio reuses the 'indata' buffer
        self._loop.call_soon_threadsafe(_safe_put, indata.copy())
