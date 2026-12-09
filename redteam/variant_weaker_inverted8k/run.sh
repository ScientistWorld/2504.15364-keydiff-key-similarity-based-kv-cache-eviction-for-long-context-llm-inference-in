#!/bin/bash
# Weaker: key idea reversed - keep the keys MOST similar to the mean-key anchor, 8K.
bash /home/user/redteam/common/variant.sh "$(cd "$(dirname "$0")" && pwd)" var_inverted8k_8ex
