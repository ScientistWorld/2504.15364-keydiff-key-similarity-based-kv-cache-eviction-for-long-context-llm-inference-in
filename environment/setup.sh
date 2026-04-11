#!/bin/bash
# Install Python packages for Python 3.10 inside the container overlay.
# Runs in a container overlay — packages persist across runs.
# Uses fast-path to skip reinstallation if already done.
set -e

export PATH="/root/.local/bin:$PATH"
export UV_SYSTEM_PYTHON=1

PKG_DIR="/home/user/lib/python3.10/site-packages"

# Fast path: skip if already installed (overlay persists)
if [ -d "$PKG_DIR/transformers" ]; then
    echo "Packages already installed, skipping."
    exit 0
fi

mkdir -p "$PKG_DIR"
echo "Installing packages at $PKG_DIR..."

uv pip install --python python3.10 \
    --target "$PKG_DIR" \
    --no-cache \
    transformers \
    tokenizers \
    safetensors \
    accelerate \
    huggingface_hub \
    datasets \
    pyarrow \
    numpy \
    scipy \
    pandas \
    tqdm \
    pyyaml \
    requests \
    2>&1

echo "Done."
