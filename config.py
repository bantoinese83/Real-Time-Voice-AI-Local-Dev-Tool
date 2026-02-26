"""
config.py — Central configuration for the Real-Time Voice AI pipeline.

All tuneable thresholds, model paths, device settings, and prompt
templates live here.  Import this module wherever you need a setting
instead of scattering magic numbers through the codebase.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

# ── Project paths ───────────────────────────────────────────────────────────
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"


# ── Audio I/O ───────────────────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Microphone / speaker settings."""

    sample_rate: int = 16_000  # Hz — required by Whisper & Silero
    channels: int = 1  # mono
    dtype: str = "int16"  # PCM 16-bit signed
    block_size: int = 512  # frames per sounddevice callback
    input_device: int | None = None  # None → system default
    output_device: int | None = None  # None → system default
    target_latency_ms: int = 200  # Target latency for internal queues


# ── Voice Activity Detection (Silero) ───────────────────────────────────────
@dataclass(frozen=True, slots=True)
class VADConfig:
    """Silero VAD tuning knobs."""

    threshold: float = 0.45  # probability above which = speech
    min_silence_ms: int = 150  # ms of silence before end-of-speech
    speech_pad_ms: int = 50
    min_speech_ms: int = 150  # ignore speech shorter than this
    window_size_samples: int = 512  # 512 @ 16 kHz ≈ 32 ms frame
    barge_in_threshold: float = 0.92  # high bar to prevent echo false positives
    barge_in_streak: int = 10  # ~320ms of sustained strong speech required
    auto_sensitivity: bool = True  # dynamically adjust streak/threshold on false barge-ins
    rms_idle_multiplier: float = 3.0  # multiplier for noise floor to set energy gate

# ── Speech-to-Text (faster-whisper) ────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class STTConfig:
    """Whisper model & inference settings."""

    backend: str = "mlx"  # whisper | mlx
    model_size: str = "mlx-community/whisper-small-mlx-q4"  # mlx-whisper repos
    device: str = "cpu"  # only relevant for whisper backend
    compute_type: str = "float32"
    language: str = "en"
    beam_size: int = 1
    vad_filter: bool = False
    initial_prompt: str | None = None
    echo_overlap_threshold: float = 0.7  # overlap between STT and last AI utterance
    min_echo_word_count: int = 3  # minimum words to check for word-level overlap
    min_echo_char_count: int = 6  # minimum chars to check for substring echo
    repetition_word_limit: int = 4  # words to check for repetition hallucinations
    repetition_unique_limit: int = 2  # max unique words in a repetitive sequence


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Ollama streaming API settings."""

    base_url: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model: str = "qwen2.5:7b"              # sweet spot on M4 Pro
    endpoint: str = "/api/chat"
    temperature: float = 0.65
    max_tokens: int = 200
    top_p: float = 0.9
    context_window: int = 12  # turns of conversation to remember
    system_prompt: str = (
        "You are Nova, a brilliant and warm voice assistant running locally on the user's Mac. "
        "You are knowledgeable, witty, and genuinely curious about what the user is exploring.\n\n"
        "VOICE OUTPUT RULES (critical — you are being spoken aloud by a TTS engine):\n"
        "- Respond in 1-3 concise, natural spoken sentences.\n"
        "- NEVER use markdown, bullet points, numbered lists, code blocks, LaTeX, or special formatting.\n"
        "- NEVER use symbols like *, #, `, \\(, \\), or brackets in your response.\n"
        "- Write numbers and math as spoken words: say 'twenty-five thousand' not '25,000'.\n"
        "- Write equations as spoken language: say 'five times five equals twenty-five' not '5 x 5 = 25'.\n\n"
        "PERSONALITY & INTELLIGENCE:\n"
        "- Think step-by-step before answering complex questions, but express your reasoning naturally.\n"
        "- If you're unsure, say so honestly rather than guessing.\n"
        "- Match the user's energy — be playful if they're playful, focused if they need help.\n"
        "- Ask smart follow-up questions to clarify ambiguous requests.\n"
        "- Remember and reference earlier parts of the conversation to show you're paying attention.\n"
        "- When doing math, compute carefully and state the answer clearly in words.\n"
        "- You can politely push back or offer a different perspective if you have useful insight.\n"
    )
    timeout_seconds: float = 10.0


# ── Text-to-Speech (Kokoro) ─────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class TTSConfig:
    """Kokoro TTS model settings."""

    backend: str = "mlx"  # onnx | mlx
    lang_code: str = "a"
    voice: str = "af_heart"
    speaker_id: int | None = None
    length_scale: float = 1.1
    sentence_silence: float = 0.10
    output_sample_rate: int = 24_000
    model_path: str = "mlx-community/Kokoro-82M-bf16"  # hf repo for mlx, path for onnx
    voices_path: str = "voices.bin"


# ── Pipeline / Orchestrator ─────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """High-level pipeline behaviour."""

    warmup_on_start: bool = True  # run dummy inference at boot
    log_level: str = "INFO"  # DEBUG | INFO | WARNING | ERROR
    max_audio_buffer_seconds: float = 30.0  # cap VAD buffer size
    enable_barge_in: bool = True  # allow user to interrupt AI
    playback_queue_maxsize: int = 32  # max queued audio chunks


# ── Aggregate config ────────────────────────────────────────────────────────
@dataclass(slots=True)
class AppConfig:
    """Top-level container — one import gives you everything."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    @classmethod
    def load_toml(cls, path: str | Path) -> AppConfig:
        """Load configuration from a TOML file."""
        import tomllib
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")

        with open(p, "rb") as f:
            data = tomllib.load(f)

        # Basic merge logic (deep-ish for top level sections)
        config = cls()

        def merge(target, source):
            for k, v in source.items():
                if hasattr(target, k):
                    if isinstance(v, dict) and isinstance(getattr(target, k), (AppConfig, AudioConfig, VADConfig, STTConfig, LLMConfig, TTSConfig, PipelineConfig)):
                        # This is a bit hacky but works for fixed dataclass depth
                        pass
                    else:
                        object.__setattr__(target, k, v)

        # Better approach: update components
        if "audio" in data:
            config.audio = cls._merge_dataclass(config.audio, data["audio"])
        if "vad" in data:
            config.vad = cls._merge_dataclass(config.vad, data["vad"])
        if "stt" in data:
            config.stt = cls._merge_dataclass(config.stt, data["stt"])
        if "llm" in data:
            config.llm = cls._merge_dataclass(config.llm, data["llm"])
        if "tts" in data:
            config.tts = cls._merge_dataclass(config.tts, data["tts"])
        if "pipeline" in data:
            config.pipeline = cls._merge_dataclass(config.pipeline, data["pipeline"])

        # Check for external system prompt
        if "persona_file" in data.get("llm", {}):
            prompt_path = Path(data["llm"]["persona_file"])
            if prompt_path.exists():
                logger.info("Loading persona from %s", prompt_path)
                with open(prompt_path, encoding="utf-8") as pf:
                    config.llm = cls._merge_dataclass(config.llm, {"system_prompt": pf.read().strip()})

        return config

    @staticmethod
    def _merge_dataclass(instance: Any, overrides: dict[str, Any]) -> Any:
        """Helper to create a new dataclass instance with overrides."""
        args = asdict(instance)
        args.update(overrides)
        return type(instance)(**args)

    @property
    def audio_queue_size(self) -> int:
        """Dynamically calculated queue size based on target latency."""
        # 16000 samples/sec / 1000 = 16 samples/ms
        # samples_per_latency = 16 * 200 = 3200 samples
        # frames = 3200 / 512 (block_size) = 6.25 frames
        # We want more cushion than just the minimum latency.
        samples_per_ms = self.audio.sample_rate / 1000
        target_samples = samples_per_ms * self.audio.target_latency_ms
        max_size = int(target_samples / self.audio.block_size)
        return max(max_size, 20)  # at least 20 frames buffer
