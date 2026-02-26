# 🎙️ Real-Time Voice AI — Local Dev Tool

A fully local, streaming voice AI pipeline that achieves sub-second end-to-end latency. No cloud APIs, no internet required.

```
Microphone → VAD → STT → LLM (streaming) → TTS → Speaker
               ↑                               ↓
          Interrupt                      Audio Buffer
          Detection                      (playback queue)
```

## ✨ Features

- **Sub-800ms latency** — voice in → voice out.
- **Streaming sentence-level TTS** — starts speaking before the LLM finishes.
- **Barge-in** — interrupt the AI mid-sentence by speaking.
- **Adaptive VAD & Barge-in** — Dynamic noise floor calibration and auto-sensitivity adjustment to reduce false triggers in noisy environments.
- **Advanced Echo Suppression** — Multi-sentence AI history and relative coverage matching to distinguish user voice from speaker loopback.
- **Session Persistence** — SQLite-based conversation memory that persists across application restarts.
- **Custom Personas** — Load system prompts from Markdown files for different AI personalities.
- **Text Normalization** — Intelligent conversion of symbols ($, £, %, &, @) to spoken words for natural TTS prosody.
- **100% local** — Runs on your laptop using Ollama, Whisper (MLX/Faster), and Kokoro.

## 🏗️ Architecture

| Stage | Tool | Latency Target |
|-------|------|---------------|
| Voice Activity Detection | Silero VAD (v5) | ~150ms |
| Speech-to-Text | MLX-Whisper / faster-whisper | ~150ms |
| LLM Inference | Ollama (qwen2.5 / mistral) | ~400ms TTFT |
| Text-to-Speech | Kokoro TTS | ~150ms |
| Audio Playback | sounddevice | ~30ms |

## 🚀 Quickstart

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.ai) installed and running
- A working microphone

### Setup

```bash
# Clone and enter the project
cd local-voice-ai

# Create virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Pull the default LLM model
ollama pull qwen2.5:7b

# Run!
python main.py
```

### CLI Options

The CLI supports several overrides to customize the experience:

```bash
python main.py                         # Run with defaults
python main.py --model mistral:7b      # Use a different Ollama model
python main.py --stt-model medium.en   # Use a specific Whisper model
python main.py --persona tutor.md      # Load a custom system prompt
python main.py --config custom.toml    # Load settings from a TOML file
python main.py --debug                 # Enable verbose logging
```

## 📁 Project Structure

```
local-voice-ai/
├── main.py              # Entrypoint, CLI parsing, initialization
├── orchestrator.py      # Core pipeline management & conversation loop
├── config.py            # Global settings & stage configurations
├── stages/
│   ├── capture.py       # Mic input + sounddevice stream
│   ├── vad.py           # Silero VAD, adaptive thresholding & barge-in
│   ├── stt.py           # Whisper (MLX/Faster) + Echo Suppression
│   ├── llm.py           # Ollama client + context management
│   ├── tts.py           # Kokoro synthesis + sentence chunking
│   └── playback.py      # Audio queue management & interrupt execution
├── utils/
│   ├── memory.py        # SQLite persistence layer
│   └── text_normalizer.py # TTS-specific string cleanup
└── requirements.txt
```

## ⚡ Key Design Decisions

### Adaptive Barge-In
To prevent the AI's own audio from triggering fixed VAD thresholds, we use a combination of:
1. **Dynamic Noise Floor**: A leaky integrator measures ambient noise when it's quiet.
2. **Auto-Sensitivity**: The streak requirement (`barge_in_streak`) increases automatically if a vocal echo is detected by the STT stage.
3. **Debounce Deadzones**: A 100ms silence window immediately after STT output to ignore acoustic artifacts.

### Advanced Echo Suppression
STT matches recent AI sentences from a rolling history buffer. We use fuzzy ratio and relative coverage checks to ensure we don't suppress short user queries (like "How?") that might accidentally overlap with AI speech.

### efficient Event Polling
The system uses a `threading.Event` based interrupt mechanism. Instead of high-frequency polling (`sleep(0.01)`), playback blocking happens in a `wait(timeout)` pattern, significantly reducing CPU idle-wait overhead.

## 📄 License

MIT
