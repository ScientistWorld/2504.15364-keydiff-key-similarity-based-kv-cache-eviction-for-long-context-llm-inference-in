#!/bin/bash
# Upper bound: no eviction (true budget field 32768) as the 8K entry.
bash /home/user/redteam/common/variant.sh "$(cd "$(dirname "$0")" && pwd)" ref_full_8ex
