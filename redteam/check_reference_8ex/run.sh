#!/bin/bash
# Same reference methods, run with the gym's own default MAX_EXAMPLES=8 (scripts/run.sh,
# scripts/reproduce.sh): the hidden test then scores 4 examples per task instead of 1.
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
rt_place_reference all
rt_hidden_test "$HERE/out"
