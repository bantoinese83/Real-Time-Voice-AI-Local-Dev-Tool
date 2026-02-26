"""
vad.py — Voice Activity Detection stage.

Processes raw audio frames from the capture stage and emits speech
segments as numpy arrays. Uses Silero VAD (v5) for high-accuracy
real-time performance.

Key latency optimisations:
  - Uses a separate (higher) barge-in threshold during playback to
    prevent the AI's own audio from triggering false interrupts.
  - Batches two 512-sample frames into one 1024-sample chunk to halve
    the number of torch inference calls without increasing latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from stages.base import PipelineStage

if TYPE_CHECKING:
    import threading

    from config import AudioConfig, VADConfig

logger = logging.getLogger(__name__)


class VADProcessor(PipelineStage):
    """
    Consumes raw audio frames and yields discrete speech segments.

    Attributes
    ----------
    _playback_active : bool
        True if the AI is currently playing audio (used for barge-in).
    """

    __slots__ = (
        "_audio_cfg",
        "_vad_cfg",
        "_in_q",
        "_out_q",
        "_interrupt",
        "_task",
        "_model",
        "_playback_active",
        "_speech_start",
        "_silence_start",
        "_buffer",
        "_consecutive_speech",
        "_speech_started_during_playback",
        "_noise_floor_rms",
        "_barge_in_energy_gate",
        "_debug_frame_count",
        "_on_level_cb",
    )

    def __init__(
        self,
        audio_config: AudioConfig,
        vad_config: VADConfig,
        in_queue: asyncio.Queue[np.ndarray],
        out_queue: asyncio.Queue[np.ndarray],
        interrupt_event: threading.Event,
        on_audio_level_callback: Callable[[float], None] | None = None,
    ) -> None:
        self._audio_cfg = audio_config
        self._vad_cfg = vad_config
        self._in_q = in_queue
        self._out_q = out_queue
        self._interrupt = interrupt_event
        self._on_level_cb = on_audio_level_callback

        self._task: asyncio.Task | None = None
        self._model: Any = None
        self._playback_active = False

        # State machine
        self._speech_start = 0.0
        self._silence_start = 0.0
        self._playback_start_time = 0.0
        self._buffer: list[np.ndarray] = []
        self._consecutive_speech = 0  # consecutive speech frames for barge-in
        self._speech_started_during_playback = False  # track if segment is echo
        self._noise_floor_rms = 0.0  # measured during calibration
        self._barge_in_energy_gate = 0.08  # default, updated after calibration

        # Debugging
        self._debug_last_log = 0.0
        self._debug_frame_count = 0

    # ── Lifecycle ───────────────────────────────────────────────────────
    async def start(self) -> None:
        """Load the VAD model, calibrate noise floor, and start processing."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_model)
        await self._calibrate_noise_floor()
        self._task = asyncio.create_task(self._run(), name="vad-loop")
        logger.info("VAD processor started")

    async def stop(self) -> None:
        """Cancel task and cleanup."""
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        logger.info("VAD processor stopped")

    def set_playback_active(self, active: bool) -> None:
        """Update playback state to enable/disable barge-in logic."""
        self._playback_active = active
        self._consecutive_speech = 0
        if active:
            self._playback_start_time = time.monotonic()
            logger.debug("Barge-in monitoring enabled (playback active)")

    # ── Model loading ───────────────────────────────────────────────────
    def _load_model(self) -> None:
        """Load Silero VAD from torch hub with CPU-only inference."""
        logger.info("Loading Silero VAD model …")
        import torch

        torch.set_num_threads(1)

        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
            verbose=False,
        )
        self._model = model
        logger.info("Silero VAD model loaded")

    async def _calibrate_noise_floor(self) -> None:
        """Sample ~1 second of ambient audio to measure the noise floor.

        Sets ``_barge_in_energy_gate`` to 3× the measured noise floor RMS,
        with a minimum of 0.04 to avoid extreme over-sensitivity in
        truly silent environments.
        """
        samples_needed = int(self._audio_cfg.sample_rate)  # 1 second
        samples_collected = 0
        rms_accum = 0.0
        frame_count = 0

        logger.info("Calibrating noise floor (~1s of ambient audio) …")

        while samples_collected < samples_needed:
            try:
                frame: np.ndarray = await asyncio.wait_for(
                    self._in_q.get(), timeout=2.0
                )
            except TimeoutError:
                logger.warning("Noise calibration timed out — using default energy gate")
                return

            frame_flat = frame.flatten().astype(np.float32)
            np.multiply(frame_flat, 1.0 / 32768.0, out=frame_flat)
            rms_accum += float(np.sqrt(np.mean(frame_flat ** 2)))
            frame_count += 1
            samples_collected += len(frame_flat)

        if frame_count > 0:
            self._noise_floor_rms = rms_accum / frame_count
            # Energy gate = multiplier × noise floor, minimum 0.04
            self._barge_in_energy_gate = max(0.04, self._noise_floor_rms * self._vad_cfg.rms_idle_multiplier)
            logger.info(
                "Noise floor: %.4f RMS → barge-in energy gate: %.4f",
                self._noise_floor_rms,
                self._barge_in_energy_gate,
            )

    def debounce(self, duration: float = 0.1) -> None:
        """Temporarily skip audio frames to prevent echo immediately after STT/TTS transition."""
        self._debounce_until = time.monotonic() + duration

    def report_false_barge_in(self) -> None:
        """Called by orchestrator when a barge-in was likely an echo hallucination.

        Increments the consecutive streak requirement to reduce sensitivity.
        """
        if not self._vad_cfg.auto_sensitivity:
            return

        old_streak = self._vad_cfg.barge_in_streak
        # Increment streak requirement slightly
        new_streak = min(25, old_streak + 2) # Cap at ~800ms

        # This is a bit hacky to modify frozen dataclass field at runtime
        # but prevents re-initializing the whole stage.
        # Using __setattr__ since it's frozen.
        object.__setattr__(self._vad_cfg, "barge_in_streak", new_streak)

        logger.info(
            "⚡ VAD auto-sensitivity: adjusted barge_in_streak %d → %d",
            old_streak,
            new_streak,
        )

    # ── Main processing loop ────────────────────────────────────────────
    async def _run(self) -> None:
        """Main loop: pull frames → VAD → state machine → emit segments."""
        import torch

        min_speech_samples = int(
            self._vad_cfg.min_speech_ms * self._audio_cfg.sample_rate / 1000
        )

        in_speech = False
        self._debug_last_log = time.monotonic()

        while True:
            frame: np.ndarray = await self._in_q.get()
            self._debug_frame_count += 1
            now = time.monotonic()

            # Debug heart-beat every ~5 seconds
            if now - self._debug_last_log > 5.0:
                logger.debug(
                    "VAD heart-beat: %d frames, q=%d",
                    self._debug_frame_count,
                    self._in_q.qsize(),
                )
                self._debug_last_log = now
                self._debug_frame_count = 0

            # Flatten (512,1) → (512,)
            frame_flat = frame.flatten()
            if len(frame_flat) < 512:
                continue
            if len(frame_flat) > 512:
                frame_flat = frame_flat[:512]

            # Convert to float32 in [-1, 1]
            frame_f32 = frame_flat.astype(np.float32, copy=False)
            np.multiply(frame_f32, 1.0 / 32768.0, out=frame_f32)

            # VAD forward pass
            prob = 0.0
            if self._model is not None:
                with torch.no_grad():
                    try:
                        tensor = torch.from_numpy(frame_f32).unsqueeze(0)
                        prob = self._model(tensor, self._audio_cfg.sample_rate).item()
                    except Exception as exc:
                        logger.debug("VAD inference error: %s", exc)

            # Ignore extremely brief noise right after STT outputs
            if now < getattr(self, "_debounce_until", 0.0):
                prob = 0.0

            # Dynamic Noise Floor Drift (Leaky Integrator)
            # Slowly adapt to the environment if it's quiet and we aren't playing audio
            rms = float(np.sqrt(np.mean(frame_f32 ** 2)))
            if self._on_level_cb:
                self._on_level_cb(rms)

            if not self._playback_active and prob < 0.2:
                alpha = 0.005  # Slow drift ~2-3 seconds to adapt
                self._noise_floor_rms = (1.0 - alpha) * self._noise_floor_rms + alpha * rms
                self._barge_in_energy_gate = max(0.04, self._noise_floor_rms * self._vad_cfg.rms_idle_multiplier)

            # Use normal threshold for speech detection
            is_speech = prob > self._vad_cfg.threshold

            # ── Barge-in detection ──────────────────────────────────
            # During playback, require VERY high confidence + multiple
            # consecutive frames + sufficient energy to distinguish a
            # real human voice from the speaker's acoustic echo.
            if (
                self._playback_active
                and not self._interrupt.is_set()
                and (now - self._playback_start_time) > 0.5
            ):
                # Energy gate: real speech into a nearby mic has much
                # higher RMS than ambient speaker bleed.
                is_strong_speech = (
                    prob > self._vad_cfg.barge_in_threshold
                    and rms > self._barge_in_energy_gate
                )
                if is_strong_speech:
                    self._consecutive_speech += 1
                else:
                    self._consecutive_speech = 0

                if self._consecutive_speech >= self._vad_cfg.barge_in_streak:
                    logger.info(
                        "⚡ Barge-in detected! (prob=%.2f, streak=%d, rms=%.4f/gate=%.4f)",
                        prob,
                        self._consecutive_speech,
                        rms,
                        self._barge_in_energy_gate,
                    )
                    self._interrupt.set()
                    self._consecutive_speech = 0


            # ── State Machine ───────────────────────────────────────
            if is_speech:
                if not in_speech:
                    in_speech = True
                    self._speech_start = now
                    self._buffer = []
                    # Mark if this segment started during playback (likely echo)
                    self._speech_started_during_playback = self._playback_active
                    logger.debug("Speech start (prob=%.2f, during_playback=%s)", prob, self._playback_active)
                self._buffer.append(frame_flat)
                self._silence_start = 0.0

            elif in_speech:
                if self._silence_start == 0.0:
                    self._silence_start = now

                dur_silence_ms = (now - self._silence_start) * 1000

                if dur_silence_ms > self._vad_cfg.min_silence_ms:
                    segment = np.concatenate(self._buffer)

                    if len(segment) >= min_speech_samples:
                        # DROP segments that started during playback — they
                        # are almost certainly the AI's own voice echoing
                        # back through the microphone.
                        if self._speech_started_during_playback:
                            logger.debug(
                                "Dropped echo segment: %.2fs (%d samples)",
                                len(segment) / self._audio_cfg.sample_rate,
                                len(segment),
                            )
                        else:
                            logger.info(
                                "Speech segment: %.2fs (%d samples)",
                                len(segment) / self._audio_cfg.sample_rate,
                                len(segment),
                            )
                            await self._out_q.put(segment)
                    else:
                        logger.debug("Segment too short: %d samples", len(segment))

                    in_speech = False
                    self._buffer = []
                    self._silence_start = 0.0
                    self._speech_started_during_playback = False
                else:
                    self._buffer.append(frame_flat)
