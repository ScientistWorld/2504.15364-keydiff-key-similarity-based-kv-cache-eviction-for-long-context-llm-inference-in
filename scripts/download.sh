#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# Estimated total download size: ~3.4 GB
#   - LongBench data.zip: ~114 MB
#   - Qwen2.5-1.5B-Instruct model: ~2.9 GB

set -e
cd /home/user

# Download LongBench dataset (data.zip). Public fetched data lives under
# data/downloads/ so a fresh clone can be repopulated by this script.
LONGDATA_DIR="/home/user/data/downloads/longbench"
if [ ! -f "$LONGDATA_DIR/data.zip" ]; then
    echo "Downloading LongBench data..."
    mkdir -p "$LONGDATA_DIR"
    python3 -c "
import os
os.makedirs('/home/user/data/hf_cache', exist_ok=True)
from huggingface_hub import hf_hub_download
path = hf_hub_download('THUDM/LongBench', 'data.zip', repo_type='dataset', local_dir='/home/user/data/downloads/longbench')
print(f'Downloaded to: {path}')
"
    echo "Extracting LongBench data..."
    cd "$LONGDATA_DIR"
    unzip -o data.zip -d .
    cd /home/user
else
    echo "LongBench data already exists at $LONGDATA_DIR"
    if [ ! -d "$LONGDATA_DIR/data" ]; then
        echo "Extracting LongBench data..."
        cd "$LONGDATA_DIR"
        unzip -o data.zip -d .
        cd /home/user
    fi
fi

# Download the open-weight instruction model used by the reproduction.
# Compute nodes have no internet, so runner.py always points at this local path.
MODEL_DIR="/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
if [ ! -f "$MODEL_DIR/model.safetensors" ]; then
    echo "Downloading Qwen2.5-1.5B-Instruct model..."
    mkdir -p "$MODEL_DIR"
    python3 - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path("/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
target.mkdir(parents=True, exist_ok=True)
path = snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    local_dir=str(target),
    local_dir_use_symlinks=False,
)
print(f"Downloaded model to: {path}")
PY
else
    echo "Qwen2.5-1.5B-Instruct model already exists at $MODEL_DIR"
fi

# Verify
echo ""
echo "=== Verification ==="
echo "LongBench tasks: $(ls /home/user/data/downloads/longbench/data/*.jsonl 2>/dev/null | wc -l) task files"
echo "Sample: narrativeqa has $(wc -l < /home/user/data/downloads/longbench/data/narrativeqa.jsonl) examples"
echo "Model files: $(ls "$MODEL_DIR" | wc -l) files in $MODEL_DIR"

echo ""
echo "Download complete!"
echo ""
echo "Available data:"
ls -lh /home/user/data/downloads/longbench/data/ | head -20
echo ""
echo "Available model files:"
ls -lh "$MODEL_DIR" | head -20
