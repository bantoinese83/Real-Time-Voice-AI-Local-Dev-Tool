#!/bin/bash

# Navigate to project directory
cd "$(dirname "$0")"

# Check if .venv exists
if [ ! -d ".venv" ]; then
    echo "❌ Error: .venv directory not found."
    echo "Please ensure you are in the project root and have run the setup."
    exit 1
fi

# M-series Metal optimizations
export OLLAMA_NUM_GPU=99
export MLX_USE_DEFAULT_DEVICE=gpu
export HF_HUB_DISABLE_PROGRESS_BARS=1

# Run with .venv python
echo "🚀 Starting Real-Time Voice AI (Python 3.12 Environment) ..."
./.venv/bin/python main.py "$@"
