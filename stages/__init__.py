"""
stages — Pipeline stage modules for Real-Time Voice AI.

Each module encapsulates one stage of the streaming pipeline:
  capture  → VAD → STT → LLM → TTS → playback
"""

from stages.capture import AudioCapture
from stages.llm import LLMClient
from stages.playback import AudioPlayback
from stages.stt import SpeechToText
from stages.tts import TextToSpeech
from stages.vad import VADProcessor

__all__ = [
    "AudioCapture",
    "VADProcessor",
    "SpeechToText",
    "LLMClient",
    "TextToSpeech",
    "AudioPlayback",
]
