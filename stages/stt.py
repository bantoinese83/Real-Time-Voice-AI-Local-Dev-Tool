"""
stt.py — Speech-to-Text inference stage.

Uses faster-whisper to transcribe speech segments received from the
VAD stage into text. Emits strings to the LLM client.

Key latency optimisations:
  - Drains stale segments from the queue before transcribing, so
    if multiple segments pile up we only process the latest.
  - Uses condition_on_previous_text=False to avoid slow context accumulation.
  - Expanded hallucination filter to catch common Whisper artefacts.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from stages.base import PipelineStage

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from faster_whisper import WhisperModel  # type: ignore

    from config import AudioConfig, STTConfig

logger = logging.getLogger(__name__)

# Common Whisper hallucinations on silence/noise
_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "Thank you.",
        "Thanks for watching!",
        "Thanks for watching.",
        "Thank you for watching.",
        "Thank you for watching!",
        "Subscribed.",
        "Subscribe.",
        "Please subscribe.",
        "Like and subscribe.",
        "Bye.",
        "Goodbye.",
        "i",
        ".",
        "",
        "you",
        "You",
        "Oh.",
        "Hmm.",
        "Mm-hmm.",
        "Uh-huh.",
        "...",
    }
)


class SpeechToText(PipelineStage):
    """
    Consumes speech segments and emits transcribed text.

    Uses a separate ThreadPoolExecutor to prevent blocking the
    asyncio event loop during Whisper's heavy inference.
    """

    __slots__ = (
        "_audio_cfg",
        "_stt_cfg",
        "_in_q",
        "_out_q",
        "_model",
        "_executor",
        "_task",
        "_mlx_lock",
        "_on_echo_cb",
        "_get_last_ai_text_cb",
        "_on_text_produced_cb",
        "_recent_ai_sentences",
    )

    def __init__(
        self,
        audio_config: AudioConfig,
        stt_config: STTConfig,
        in_queue: asyncio.Queue[np.ndarray],
        out_queue: asyncio.Queue[str],
        mlx_lock: threading.Lock | None = None,
        on_echo_callback: Callable[[], None] | None = None,
        get_last_ai_text_callback: Callable[[], str | None] | None = None,
        on_text_produced_callback: Callable[[], None] | None = None,
    ) -> None:
        self._audio_cfg = audio_config
        self._stt_cfg = stt_config
        self._in_q = in_queue
        self._out_q = out_queue
        self._recent_ai_sentences: collections.deque[str] = collections.deque(maxlen=5)
        self._mlx_lock = mlx_lock
        self._on_echo_cb = on_echo_callback
        self._get_last_ai_text_cb = get_last_ai_text_callback
        self._on_text_produced_cb = on_text_produced_callback

        self._model: WhisperModel | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        self._task: asyncio.Task | None = None

    # ── Lifecycle ───────────────────────────────────────────────────────
    async def start(self) -> None:
        """Start the transcription consumer loop."""
        self._task = asyncio.create_task(self._run(), name="stt-loop")
        logger.info("STT processor started")

    async def stop(self) -> None:
        """Shutdown executor and cancel task."""
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._executor.shutdown(wait=False, cancel_futures=True)
        logger.info("STT processor stopped")

    def set_last_ai_text(self, text: str) -> None:
        """Inform STT of what the AI just said to help filter echoes."""
        self._recent_ai_sentences.append(text.lower().strip())

    def _is_echo(self, text: str) -> bool:
        """Check if the transcribed text is likely just an echo of the AI."""
        t = text.lower().strip()
        tokens = t.split()

        # 3. Echo repetition (hallucination)
        # e.g. "thank you thank you thank you"
        if len(tokens) >= self._stt_cfg.repetition_word_limit:
            unique = set(tokens)
            if len(unique) <= self._stt_cfg.repetition_unique_limit:
                logger.debug("Dropped repetition hallucination")
                return True

        if len(tokens) > self._stt_cfg.min_echo_word_count:
            candidates = list(self._recent_ai_sentences)
            if self._get_last_ai_text_cb:
                full_last = (self._get_last_ai_text_cb() or "").lower()
                if full_last:
                    candidates.append(full_last)

            for candidate in candidates:
                if not candidate:
                    continue

                # 1. Sequence overlap (fuzzy)
                from difflib import SequenceMatcher

                ratio = SequenceMatcher(None, t, candidate).ratio()
                if ratio > self._stt_cfg.echo_overlap_threshold:
                    logger.debug("Dropped echo (simple overlap: %.2f)", ratio)
                    return True

                # 2. Substring match (exact)
                if (len(t) > self._stt_cfg.min_echo_char_count and t in candidate) and len(t) >= 0.3 * len(candidate):
                        logger.debug("Dropped echo (substring match)")
                        return True

        return False

    # ── Model loading ───────────────────────────────────────────────────
    def load_model(self) -> None:
        """Load the Whisper model (MLX or Faster-Whisper)."""
        if self._stt_cfg.backend == "mlx":
            import mlx_whisper
            from huggingface_hub import snapshot_download

            # Resolve repo ID to local path to avoid network checks on every run
            repo_id = self._stt_cfg.model_size
            try:
                # Try local cache first (instant)
                self._resolved_model_path = snapshot_download(repo_id, local_files_only=True)
            except Exception:
                # Fallback to network download if not found
                logger.info("Model '%s' not found in cache, downloading ...", repo_id)
                self._resolved_model_path = snapshot_download(repo_id)

            self._model = mlx_whisper
            logger.info("Using MLX-Whisper backend with model '%s'", repo_id)
        else:
            from faster_whisper import WhisperModel
            logger.info(
                "Loading Whisper model '%s' (device=%s, compute=%s) …",
                self._stt_cfg.model_size,
                self._stt_cfg.device,
                self._stt_cfg.compute_type,
            )
            t0 = time.perf_counter()
            self._model = WhisperModel(
                model_size_or_path=self._stt_cfg.model_size,
                device=self._stt_cfg.device,
                compute_type=self._stt_cfg.compute_type,
                local_files_only=False,
                cpu_threads=4,
            )
            elapsed = time.perf_counter() - t0
            logger.info("Whisper model loaded in %.2fs", elapsed)

    def warmup(self) -> None:
        """Perform a dummy transcription to warm up the model."""
        if self._model is None:
            return
        logger.info("Warming up Whisper …")
        dummy = np.zeros(self._audio_cfg.sample_rate, dtype=np.int16)
        self._transcribe(dummy)
        logger.info("Whisper warm-up complete")

    # ── Main processing loop ────────────────────────────────────────────
    async def _run(self) -> None:
        """Continuously pull audio segments → transcribe → emit text."""
        loop = asyncio.get_event_loop()

        while True:
            # Wait for at least one segment
            audio: np.ndarray = await self._in_q.get()

            # Drain any stale segments — always transcribe the LATEST one
            # This prevents queue backup when STT is slower than VAD
            while not self._in_q.empty():
                try:
                    newer = self._in_q.get_nowait()
                    # Concatenate if segments are close together, or just
                    # use the newer one if they're too far apart
                    if len(audio) + len(newer) < self._audio_cfg.sample_rate * 10:
                        audio = np.concatenate([audio, newer])
                    else:
                        audio = newer
                    logger.debug("Merged stale STT segment (q=%d)", self._in_q.qsize())
                except asyncio.QueueEmpty:
                    break

            t0 = time.perf_counter()
            text = await loop.run_in_executor(self._executor, self._transcribe, audio)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if text:
                # Echo filter (loopback prevention)
                if self._is_echo(text):
                    logger.debug("STT suppressed echo: %s", text)
                    if self._on_echo_cb:
                        self._on_echo_cb()
                    continue

                logger.info("STT [%.0fms]: %s", elapsed_ms, text)
                await self._out_q.put(text)
                if self._on_text_produced_cb:
                    self._on_text_produced_cb()
            else:
                logger.debug("STT empty (%.0fms)", elapsed_ms)

    # ── Blocking transcription (runs in executor) ───────────────────────
    def _transcribe(self, audio: np.ndarray) -> str:
        """Run whisper on a speech segment. Returns cleaned transcript."""
        if self._model is None:
            return ""

        # Convert int16 → float32 normalised
        audio_f32 = audio.astype(np.float32)
        np.multiply(audio_f32, 1.0 / 32768.0, out=audio_f32)

        if self._stt_cfg.backend == "mlx":
            # MLX Whisper transcribes directly — hold GPU lock
            lock = self._mlx_lock
            if lock:
                lock.acquire()
            try:
                result = self._model.transcribe(
                    audio_f32,
                    path_or_hf_repo=getattr(self, "_resolved_model_path", self._stt_cfg.model_size),
                    language=self._stt_cfg.language,
                    condition_on_previous_text=False,
                )
            finally:
                if lock:
                    lock.release()
            full_text = result.get("text", "").strip()
        else:
            # Faster Whisper uses segments generator
            segments, _ = self._model.transcribe(
                audio_f32,
                language=self._stt_cfg.language,
                beam_size=self._stt_cfg.beam_size,
                vad_filter=self._stt_cfg.vad_filter,
                initial_prompt=self._stt_cfg.initial_prompt,
                condition_on_previous_text=False,
                without_timestamps=True,
            )

            parts: list[str] = []
            for seg in segments:
                text = seg.text.strip()
                if text and text not in _HALLUCINATIONS:
                    parts.append(text)

            full_text = " ".join(parts).strip()

        # Final hallucination filter
        if full_text in _HALLUCINATIONS:
            return ""

        # Too short to be meaningful
        if len(full_text) < 2:
            return ""

        return full_text
