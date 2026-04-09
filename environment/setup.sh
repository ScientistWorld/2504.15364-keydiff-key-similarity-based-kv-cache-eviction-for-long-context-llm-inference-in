#!/bin/bash
# Install Python packages for Python 3.12.
# All packages are installed to /home/user/lib/python3.12/site-packages/ and
# /home/user/.local/lib/python3.12/site-packages/ which are in the PYTHONPATH.
set -e

export PATH="/root/.local/bin:$PATH"

# Install torch (CUDA 12.1) - CPU fallback for build, GPU wheels downloaded separately
# torch is already available in /home/user/lib/python3.12/site-packages/

# Install remaining packages using uv for Python 3.12
uv pip install --python python3.12 --target /home/user/lib/python3.12/site-packages/ \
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
uv pip install --python python3.12 --user typing_extensions \
    2>&1 | tail -3
