"""
main.py — Entrypoint for the Real-Time Voice AI application.

This script parses command-line arguments, configures logging,
and initializes the VoiceAIPipeline orchestrator.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
import warnings
from pathlib import Path

# Disable noisy HF progress bars for a cleaner CLI experience
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from config import AppConfig
from orchestrator import VoiceAIPipeline


def configure_logging(level: str = "INFO") -> None:
    """Set up structured logging with suppressed third-party noise."""
    log_level = getattr(logging, level.upper(), logging.INFO)

    fmt = "%(asctime)s.%(msecs)03d │ %(name)-18s │ %(levelname)-5s │ %(message)s"
    datefmt = "%H:%M:%S"

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))

    root = logging.getLogger()
    root.setLevel(log_level)
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    _noisy_loggers = (
        "httpx",
        "httpcore",
        "urllib3",
        "faster_whisper",
        "phonemizer",
        "phonemizer_fork",
        "torch",
        "transformers",
        "huggingface_hub",
        "spacy",
        "thinc",
    )
    for name in _noisy_loggers:
        logging.getLogger(name).setLevel(logging.ERROR)

    # Suppress Python-level warnings from noisy libs
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\..*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\..*")
    warnings.filterwarnings("ignore", message=".*words count mismatch.*")


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="🎙️  Real-Time Voice AI — Local Dev Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s                        # run with defaults\n"
            "  %(prog)s --model mistral:7b      # use a different LLM\n"
            "  %(prog)s --stt-model small.en    # higher quality STT\n"
            "  %(prog)s --debug                 # verbose logging\n"
        ),
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:7b",
        help="Ollama LLM model (default: qwen2.5:7b)",
    )
    parser.add_argument(
        "--stt-model",
        default="mlx-community/whisper-small-mlx-q4",
        help="Whisper model size (default: mlx-community/whisper-small-mlx-q4)",
    )
    parser.add_argument(
        "--tts-voice",
        default="af_heart",
        help="Kokoro TTS voice (default: af_heart)",
    )
    parser.add_argument(
        "--tts-speed",
        type=float,
        default=1.0,
        help="TTS speech speed multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip model warm-up at startup",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--no-barge-in",
        action="store_true",
        help="Disable barge-in (user interrupt)",
    )
    parser.add_argument(
        "--config",
        help="Path to an external TOML config file",
    )
    parser.add_argument(
        "--persona",
        help="Path to a Markdown file containing the system prompt (overrides config/default)",
    )

    args = parser.parse_args()

    # Build config
    config = AppConfig.load_toml(args.config) if args.config else AppConfig()

    # CLI Overrides
    if args.model != "qwen2.5:7b":
        config = config._merge_dataclass(config.llm, {"model": args.model})

    # We need to reconstruct the top level config when sub-dataclasses change
    # or just use simpler manual updates since AppConfig is mutable for top level fields
    if args.model:
        config.llm = config._merge_dataclass(config.llm, {"model": args.model})
    if args.stt_model:
        config.stt = config._merge_dataclass(config.stt, {"model_size": args.stt_model})
    if args.tts_voice:
        config.tts = config._merge_dataclass(config.tts, {"voice": args.tts_voice})
    if args.tts_speed != 1.0:
        config.tts = config._merge_dataclass(config.tts, {"length_scale": args.tts_speed})

    # Pipeline overrides
    pipe_updates = {
        "warmup_on_start": not args.no_warmup,
        "log_level": "DEBUG" if args.debug else "INFO",
        "enable_barge_in": not args.no_barge_in,
    }
    config.pipeline = config._merge_dataclass(config.pipeline, pipe_updates)

    # Persona override (highest priority)
    if args.persona:
        persona_path = Path(args.persona)
        if persona_path.exists():
            with open(persona_path) as f:
                config.llm = config._merge_dataclass(config.llm, {"system_prompt": f.read().strip()})
        else:
            print(f"Error: Persona file not found: {args.persona}")
            sys.exit(1)

    # Run
    configure_logging(config.pipeline.log_level)
    pipeline = VoiceAIPipeline(config)

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(pipeline.run())


if __name__ == "__main__":
    main()
