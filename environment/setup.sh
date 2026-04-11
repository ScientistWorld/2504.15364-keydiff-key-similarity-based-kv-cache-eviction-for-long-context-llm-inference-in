#!/bin/bash
# Install Python packages for Python 3.10.
# All packages are installed to /home/user/lib/python3.10/site-packages/ and
# /home/user/.local/lib/python3.10/site-packages/ which are in the PYTHONPATH.
set -e

export PATH="/root/.local/bin:$PATH"

# Check if packages are already installed (fast path)
if [ -d "/home/user/lib/python3.10/site-packages/transformers" ]; then
    echo "Packages already installed, skipping."
    exit 0
fi

# Install packages using uv for Python 3.10
uv pip install --python python3.10 --target /home/user/lib/python3.10/site-packages/ \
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
    2>&1 | tail -5

# typing_extensions goes to user site-packages
uv pip install --python python3.10 --user typing_extensions \
    2>&1 | tail -3
