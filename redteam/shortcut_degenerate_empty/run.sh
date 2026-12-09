#!/bin/bash
# Degenerate output: empty predictions for the budgeted entries (true budget fields kept).
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
rt_place_reference 0,1 nokd8
rm -f /home/user/logs/task_keydiff_6k_*
rt_place --src ref_keydiff8k_8ex --prefix keydiff --examples 0,1 --empty
rt_place --src ref_keydiff6k_8ex --prefix keydiff_6k --examples 0,1 --empty
rt_hidden_test "$HERE/out"
