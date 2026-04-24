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

if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "ERROR: huggingface-cli is required. Run environment/setup.sh before scripts/download.sh." >&2
    exit 1
fi

# Download LongBench dataset (data.zip). Public fetched data lives under
# data/downloads/ so a fresh clone can be repopulated by this script.
LONGDATA_DIR="/home/user/data/downloads/longbench"
if [ ! -f "$LONGDATA_DIR/data.zip" ]; then
    echo "Downloading LongBench data..."
    mkdir -p "$LONGDATA_DIR"
    HF_HOME="${HF_HOME:-/home/user/data/hf_cache}" \
        huggingface-cli download zai-org/LongBench data.zip \
        --repo-type dataset \
        --local-dir "$LONGDATA_DIR" \
        --local-dir-use-symlinks False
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
# Compute nodes have no internet, so runner.py points at shared storage when
# available and falls back to this local path otherwise.
MODEL_DIR="/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
if [ -f /home/user/shared/models/Qwen2.5-1.5B-Instruct/config.json ] && ls /home/user/shared/models/Qwen2.5-1.5B-Instruct/*.safetensors >/dev/null 2>&1; then
    echo "Shared Qwen2.5-1.5B-Instruct model already available at /home/user/shared/models/Qwen2.5-1.5B-Instruct"
elif [ ! -f "$MODEL_DIR/config.json" ] || ! ls "$MODEL_DIR"/*.safetensors >/dev/null 2>&1; then
    echo "Downloading Qwen2.5-1.5B-Instruct model..."
    mkdir -p "$MODEL_DIR"
    HF_HOME="${HF_HOME:-/home/user/data/hf_cache}" \
        huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
        --local-dir "$MODEL_DIR" \
        --local-dir-use-symlinks False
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
