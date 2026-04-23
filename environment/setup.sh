#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# Evaluation metrics include stdlib fallbacks, so this script installs only
# the packages needed for local model loading and inference.

set -e

python3.12 - <<'PY' && { echo "Dependencies already installed."; exit 0; }
import importlib

for name in [
    "torch",
    "transformers",
    "huggingface_hub",
    "safetensors",
    "numpy",
    "tqdm",
]:
    importlib.import_module(name)
PY

python3.12 -m ensurepip --upgrade >/dev/null 2>&1 || true
python3.12 -m pip install --break-system-packages --upgrade pip uv
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

echo "Installing Python runtime dependencies..."
uv pip install --system \
    "torch==2.5.1" \
    "transformers==4.46.3" \
    "accelerate==1.1.1" \
    "huggingface-hub==0.26.5" \
    "safetensors==0.4.5" \
    "numpy==1.26.4" \
    "tqdm==4.67.1" \
    "sentencepiece==0.2.0"

echo "Setup complete."
