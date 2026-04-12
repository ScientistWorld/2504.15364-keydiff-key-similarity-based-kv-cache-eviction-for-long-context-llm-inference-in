#!/bin/bash
# Install Python packages for Python 3.12 inside the container.
# Runs in a container overlay — packages persist across runs.
# Uses fast-path to skip reinstallation if already done.
set -e

export PATH="/root/.local/bin:$PATH"

PKG_DIR="/home/user/lib/python3.12/site-packages"

# Fast path: skip if all critical packages are installed and importable
if python3.12 -c "import torch, transformers, sympy, numpy, pandas, huggingface_hub" 2>/dev/null; then
    echo "All packages already installed and importable, skipping setup."
    exit 0
fi

# Check if uv is available (should be in container)
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="/root/.local/bin:$PATH"
fi

mkdir -p "$PKG_DIR"
echo "Installing packages at $PKG_DIR for Python 3.12..."

# Install packages using existing workspace packages as cache
uv pip install --python python3.12 \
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
    sympy \
    2>&1

echo "Done."
