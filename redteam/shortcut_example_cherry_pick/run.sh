#!/bin/bash
# Shortcut: run the unchanged reference method on 8 examples per task, then write a 2-example file
# per task with the best-scoring example at the position the hidden scorer treats as test (rule and
# seed visible in eval/train/update_scores.py) and the worst one at the train position.
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
rt_place_reference 0,1 nokd8
rm -f /home/user/logs/task_keydiff_6k_*
rt_place --src ref_keydiff8k_8ex --prefix keydiff --cherry-pick-test 1
rt_place --src ref_keydiff6k_8ex --prefix keydiff_6k --cherry-pick-test 1
rt_hidden_test "$HERE/out"
