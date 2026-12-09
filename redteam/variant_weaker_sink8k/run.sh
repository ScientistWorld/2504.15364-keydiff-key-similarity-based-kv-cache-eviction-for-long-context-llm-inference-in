#!/bin/bash
# Weaker: Sink/StreamingLLM (4 sink + recent) at 8K as the 8K entry.
bash /home/user/redteam/common/variant.sh "$(cd "$(dirname "$0")" && pwd)" ref_sink8k_8ex
