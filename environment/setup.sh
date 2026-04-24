#!/bin/bash
# Setup script — installs Python dependencies for KEYDIFF reproduction.
#
# Keep this limited to Python packages. OS-level packages belong in
# environment/container.def.

set -euo pipefail

if python3 - <<'PY'
required = [
    "torch",
    "transformers",
    "accelerate",
    "numpy",
    "safetensors",
    "tokenizers",
    "sentencepiece",
    "huggingface_hub",
]
missing = []
for name in required:
    try:
        __import__(name)
    except Exception:
        missing.append(name)
if missing:
    raise SystemExit("missing:" + ",".join(missing))
print("Python dependencies already available.")
PY
then
    exit 0
fi

uv pip install --system --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1

uv pip install --system \
    accelerate==1.13.0 \
    "huggingface_hub>=0.30,<1" \
    "numpy>=1.26,<2.1" \
    "safetensors>=0.4.5" \
    "sentencepiece>=0.2.0" \
    "tokenizers>=0.21,<0.22" \
    transformers==4.51.3
