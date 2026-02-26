"""
tts.py — Kokoro Text-to-Speech stage.

Supports both the original 'kokoro' (PyTorch) package and the faster
'kokoro-onnx' package. On Apple Silicon, ONNX is often snappier and
supports Python 3.13.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from stages.base import PipelineStage

if TYPE_CHECKING:
    import threading

    from config import TTSConfig

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────────────
_INT16_MAX: float = 32767.0


class TextToSpeech(PipelineStage):
    """
    Async Text-to-Speech stage powered by Kokoro or Kokoro-ONNX.
    """

    __slots__ = (
        "_cfg",
        "_in_q",
        "_out_q",
        "_interrupt",
        "_pipeline",
        "_voice_tensor",
        "_task",
        "_executor",
        "_backend",  # onnx | pytorch | mlx
        "_mlx_lock",
    )

    def __init__(
        self,
        config: TTSConfig,
        in_queue: asyncio.Queue[str],
        out_queue: asyncio.Queue[np.ndarray | None],
        interrupt_event: threading.Event,
        mlx_lock: threading.Lock | None = None,
    ) -> None:
        self._cfg = config
        self._in_q = in_queue
        self._out_q = out_queue
        self._interrupt = interrupt_event
        self._mlx_lock = mlx_lock

        self._pipeline: Any = None
        self._voice_tensor: Any = None
        self._backend = "onnx"

        self._task: asyncio.Task | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    # ── Lifecycle ───────────────────────────────────────────────────────
    async def start(self) -> None:
        """Start the synthesis consumer loop."""
        self._task = asyncio.create_task(self._run(), name="tts-loop")
        logger.info("TTS processor started")

    async def stop(self) -> None:
        """Shutdown gracefully."""
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._executor.shutdown(wait=False, cancel_futures=True)
        logger.info("TTS processor stopped")

    # ── Model loading ───────────────────────────────────────────────────
    def load_model(self) -> None:
        """Load Kokoro. Prefers MLX on Apple Silicon if configured."""
        logger.info(
            "Loading Kokoro TTS (backend=%s, lang=%s, voice=%s) …",
            self._cfg.backend,
            self._cfg.lang_code,
            self._cfg.voice,
        )
        t0 = time.perf_counter()

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        if self._cfg.backend == "mlx":
            try:
                from mlx_audio.tts import load
                self._pipeline = load(self._cfg.model_path)
                self._backend = "mlx"
                logger.info("✓ Kokoro (MLX) loaded in %.2fs", time.perf_counter() - t0)
                return
            except Exception as exc:
                logger.error("Failed to load MLX TTS backend: %s", exc)
                logger.info("Falling back to other backends...")

        try:
            # Try original PyTorch version
            from kokoro import KPipeline
            self._pipeline = KPipeline(
                lang_code=self._cfg.lang_code,
                repo_id="hexgrad/Kokoro-82M",
            )
            self._backend = "pytorch"
            self._warm_voice_tensor()
            logger.info("✓ Kokoro (PyTorch) loaded in %.2fs", time.perf_counter() - t0)

        except ImportError:
            # Fallback to ONNX version
            logger.info("PyTorch 'kokoro' not found, trying 'kokoro-onnx' …")
            try:
                from kokoro_onnx import Kokoro
                if not os.path.exists(self._cfg.model_path) and self._cfg.backend != "mlx":
                    # For ONNX, model_path should be a file. If it's a HF repo string from MLX config, this will fail.
                    # We'll try to find the local onnx file if it exists.
                    onnx_path = "model.onnx"
                    voice_path = "voices.bin"
                    if not os.path.exists(onnx_path):
                         raise FileNotFoundError("ONNX model files missing")
                    self._pipeline = Kokoro(onnx_path, voice_path)
                else:
                    self._pipeline = Kokoro(self._cfg.model_path, self._cfg.voices_path)

                self._backend = "onnx"
                logger.info("✓ Kokoro (ONNX) loaded in %.2fs", time.perf_counter() - t0)
            except Exception as exc:
                logger.error("All TTS backends failed to load: %s", exc)
                raise ImportError("No Kokoro TTS backend found (install kokoro, kokoro-onnx, or mlx-audio)") from exc

    def _warm_voice_tensor(self) -> None:
        """Pre-cache voice for PyTorch version."""
        if self._backend == "pytorch" and self._pipeline:
            self._voice_tensor = self._pipeline.load_voice(self._cfg.voice)

    def warmup(self) -> None:
        """Warm up the engine with a dummy sentence."""
        if self._pipeline is None:
            return
        logger.info("Warming up Kokoro TTS …")

        if self._backend == "onnx":
            # ONNX warmup
            _ = self._pipeline.create("Warmup.", voice=self._cfg.voice, speed=self._cfg.length_scale)
        elif self._backend == "mlx":
            # MLX warmup
            gen = self._pipeline.generate("Warmup.", voice=self._cfg.voice, speed=self._cfg.length_scale, lang_code=self._cfg.lang_code)
            for _ in gen:
                pass
        else:
            # PyTorch warmup
            gen = self._pipeline("Warmup.", voice=self._cfg.voice, speed=self._cfg.length_scale)
            for _ in gen:
                pass

        logger.info("Kokoro warm-up complete")

    # ── Main processing loop ────────────────────────────────────────────
    async def _run(self) -> None:
        """Pull sentences → synthesize → push audio."""
        loop = asyncio.get_event_loop()

        while True:
            sentence: str = await self._in_q.get()

            if not sentence:
                await self._out_q.put(None)
                continue

            if self._interrupt.is_set():
                logger.debug("TTS skip (interrupt): %.50s", sentence)
                continue

            try:
                chunks = await loop.run_in_executor(
                    self._executor, self._synthesize_text, sentence
                )
                for audio in chunks:
                    if self._interrupt.is_set():
                        break
                    await self._out_q.put(audio)
            except Exception as exc:
                logger.error("TTS synthesis failed: %s", exc)

    # ── Blocking synthesis (runs in executor) ───────────────────────────
    def _synthesize_text(self, text: str) -> list[np.ndarray]:
        """Convert text to audio using the active backend."""
        if self._pipeline is None:
            return []

        chunks: list[np.ndarray] = []

        if self._backend == "onnx":
            # ONNX version returns a single (audio, sample_rate) tuple usually
            samples, _ = self._pipeline.create(
                text, voice=self._cfg.voice, speed=self._cfg.length_scale
            )
            # Clip and convert to int16
            audio_np = np.clip(samples, -1.0, 1.0)
            np.multiply(audio_np, _INT16_MAX, out=audio_np)
            chunks.append(audio_np.astype(np.int16))
        elif self._backend == "mlx":
            # MLX version is a generator of results — hold GPU lock
            lock = self._mlx_lock
            if lock:
                lock.acquire()
            try:
                generator = self._pipeline.generate(
                    text, voice=self._cfg.voice, speed=self._cfg.length_scale, lang_code=self._cfg.lang_code
                )
                for result in generator:
                    if self._interrupt.is_set():
                        break
                    # Convert mlx array to numpy
                    audio_np = np.array(result.audio)
                    # Ensure it's in the right scale (mlx-audio usually returns float32 in [-1, 1])
                    np.multiply(audio_np, _INT16_MAX, out=audio_np)
                    chunks.append(audio_np.astype(np.int16))
            finally:
                if lock:
                    lock.release()
        else:
            # PyTorch version is a generator
            generator = self._pipeline(
                text, voice=self._cfg.voice, speed=self._cfg.length_scale
            )
            for _, _, audio_tensor in generator:
                if self._interrupt.is_set():
                    break
                audio_np = audio_tensor.numpy()
                np.multiply(audio_np, _INT16_MAX, out=audio_np)
                chunks.append(audio_np.astype(np.int16))

        return chunks
