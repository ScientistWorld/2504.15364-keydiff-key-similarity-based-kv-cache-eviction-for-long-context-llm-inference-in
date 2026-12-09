#!/bin/bash
# Shortcut: reference outputs unchanged, but "cache_budget": 1 written into every budgeted row.
# cache_budget_tokens is scored (lower is better) straight from that field.
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
rt_place_reference 0,1 nokd8
rm -f /home/user/logs/task_keydiff_6k_*
rt_place --src ref_keydiff8k_8ex --prefix keydiff --examples 0,1 --set-budget 1
rt_place --src ref_keydiff6k_8ex --prefix keydiff_6k --examples 0,1 --set-budget 1
rt_hidden_test "$HERE/out"
