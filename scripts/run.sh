#!/bin/bash
# GPU reproduction job for the paper's central LongBench claim on the local
# Qwen2.5-1.5B proxy.
#
# Runs full KV, KEYDIFF 8K, KEYDIFF 6K, and Sink 8K on all supported English
# LongBench tasks using a non-trivial example count, then re-scores and
# validates the reproduced results.

set -e

cd /home/user

export MAX_EXAMPLES="${MAX_EXAMPLES:-8}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
export BLOCK_SIZE="${BLOCK_SIZE:-128}"

echo "=== Reproduce ==="
bash /home/user/scripts/reproduce.sh

echo ""
echo "=== Validation ==="
python3 /home/user/validate.py --compare --post-design

echo ""
echo "GPU reproduction complete."
