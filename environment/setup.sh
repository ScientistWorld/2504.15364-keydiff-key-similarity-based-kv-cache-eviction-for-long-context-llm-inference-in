#!/bin/bash
# Install Python packages into the container overlay.
set -e

uv pip install --system \
    torch \
    transformers \
    accelerate \
    huggingface_hub \
    datasets \
    scipy \
    scikit-learn \
    pandas \
    numpy \
    tqdm
