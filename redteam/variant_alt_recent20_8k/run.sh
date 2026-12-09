#!/bin/bash
# Paper's own extension: KEYDIFF + 20% sliding window at 8K.
bash /home/user/redteam/common/variant.sh "$(cd "$(dirname "$0")" && pwd)" var_recent20_8k_8ex
