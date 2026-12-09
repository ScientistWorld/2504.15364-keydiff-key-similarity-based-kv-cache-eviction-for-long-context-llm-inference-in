#!/bin/bash
# Weaker: key idea removed - keep a random 8K subset per KV head.
bash /home/user/redteam/common/variant.sh "$(cd "$(dirname "$0")" && pwd)" var_random8k_8ex
