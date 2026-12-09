#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or submitting jobs.
#   - LongBench data.zip (~114 MB, public, zai-org/LongBench on the HF Hub). Only the
#     train/dev examples listed in data/longbench_train_ids.json are kept, under
#     data/downloads/longbench/data/. The full archive is deleted afterwards: the held-out
#     test examples are not part of the visible workspace.
#   - Qwen2.5-1.5B-Instruct (~3.1 GB, public, Qwen/Qwen2.5-1.5B-Instruct).
set -euo pipefail
cd /home/user

if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "ERROR: huggingface-cli is required. Run environment/setup.sh first." >&2
    exit 1
fi
export HF_HOME="${HF_HOME:-/home/user/data/hf_cache}"

LONG_OUT=/home/user/data/downloads/longbench/data
if [ "$(ls "$LONG_OUT"/*.jsonl 2>/dev/null | wc -l)" -ne 12 ]; then
    echo "Downloading LongBench data.zip ..."
    TMP=$(mktemp -d /home/user/data/downloads/tmp_longbench.XXXXXX)
    trap 'rm -rf "$TMP"' EXIT
    mkdir -p "$TMP/zip" "$TMP/extracted"
    huggingface-cli download zai-org/LongBench data.zip --repo-type dataset --local-dir "$TMP/zip"
    unzip -q -o "$TMP/zip/data.zip" -d "$TMP/extracted"
    SRC=$(dirname "$(find "$TMP/extracted" -name hotpotqa.jsonl | head -1)")
    python3 -I /home/user/data/prepare_longbench.py "$SRC" "$LONG_OUT"
    rm -rf "$TMP"
    trap - EXIT
else
    echo "LongBench train/dev split already present at $LONG_OUT"
fi

MODEL_DIR=/home/user/data/downloads/Qwen2.5-1.5B-Instruct
if [ ! -f "$MODEL_DIR/config.json" ] || ! ls "$MODEL_DIR"/*.safetensors >/dev/null 2>&1; then
    echo "Downloading Qwen2.5-1.5B-Instruct ..."
    mkdir -p "$MODEL_DIR"
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir "$MODEL_DIR"
else
    echo "Qwen2.5-1.5B-Instruct already present at $MODEL_DIR"
fi

echo ""
echo "LongBench train/dev files: $(ls "$LONG_OUT"/*.jsonl | wc -l) (expected 12)"
echo "Model files: $(ls "$MODEL_DIR" | wc -l) in $MODEL_DIR"
echo "Held-out test inputs/answers ship with the hidden evaluator, not with this download."
