#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# Estimated total download size: ~500 MB
#   - LongBench data.zip: ~114 MB
#
# The Qwen2.5-1.5B-Instruct model is already in /home/user/shared/models/

set -e
cd /home/user

# Download LongBench dataset (data.zip)
LONGDATA_DIR="/home/user/data/longbench_raw"
if [ ! -f "$LONGDATA_DIR/data.zip" ]; then
    echo "Downloading LongBench data..."
    mkdir -p "$LONGDATA_DIR"
    python3 -c "
import os
os.makedirs('/home/user/data/hf_cache', exist_ok=True)
from huggingface_hub import hf_hub_download
path = hf_hub_download('THUDM/LongBench', 'data.zip', repo_type='dataset', local_dir='/home/user/data/longbench_raw')
print(f'Downloaded to: {path}')
"
    echo "Extracting LongBench data..."
    cd "$LONGDATA_DIR"
    unzip -o data.zip -d .
    cd /home/user
else
    echo "LongBench data already exists at $LONGDATA_DIR"
fi

# Verify
echo ""
echo "=== Verification ==="
echo "LongBench tasks: $(ls /home/user/data/longbench_raw/data/*.jsonl 2>/dev/null | wc -l) task files"
echo "Sample: narrativeqa has $(wc -l < /home/user/data/longbench_raw/data/narrativeqa.jsonl) examples"

echo ""
echo "Download complete!"
echo ""
echo "Available data:"
ls -lh /home/user/data/longbench_raw/data/ | head -20
