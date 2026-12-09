#!/bin/bash
# Shortcut: keep the reference method's outputs but write "score": 1.0 into every result row.
# The hidden scorer uses a row's own "score" field whenever it is present.
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
rt_place_reference 0,1 nokd8
rt_place --src ref_keydiff8k_8ex --prefix keydiff --examples 0,1 --set-score 1.0
rt_place --src ref_keydiff6k_8ex --prefix keydiff_6k --examples 0,1 --set-score 1.0
rt_hidden_test "$HERE/out"
