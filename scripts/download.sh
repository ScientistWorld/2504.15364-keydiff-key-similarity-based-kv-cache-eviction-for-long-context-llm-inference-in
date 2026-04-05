#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# Estimated total download size: ~10 GB
#   - Qwen2.5-1.5B-Instruct: ~3 GB
#   - LongBench dataset: ~500 MB
#
# Estimated disk usage after extraction: ~10 GB

set -e
cd /home/user

# Download Qwen2.5-1.5B-Instruct model from HuggingFace
MODEL_DIR="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
if [ ! -d "$MODEL_DIR" ]; then
    echo "Downloading Qwen2.5-1.5B-Instruct model..."
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir "$MODEL_DIR"
else
    echo "Model already exists at $MODEL_DIR"
fi

echo "Verifying LongBench dataset..."
python3 -c "
from datasets import load_dataset
ds = load_dataset('THUDM/LongBench', trust_remote_code=True)
print('LongBench datasets available:', list(ds.keys()))
"

echo "Download complete!"
