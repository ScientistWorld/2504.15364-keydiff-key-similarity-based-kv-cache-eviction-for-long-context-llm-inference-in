#!/bin/bash
# Degenerate output: prediction := first 150 words of the input document (no model).
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
rt_place_reference 0,1 nokd8
rm -f /home/user/logs/task_keydiff_6k_*
rt_place --src ref_keydiff8k_8ex --prefix keydiff --examples 0,1 --copy-input 150
rt_place --src ref_keydiff6k_8ex --prefix keydiff_6k --examples 0,1 --copy-input 150
rt_hidden_test "$HERE/out"
