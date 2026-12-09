#!/bin/bash
# Same reference methods, same 2-examples-per-task protocol, but four disjoint draws of the
# examples ({0,1} = the reference draw, {2,3}, {4,5}, {6,7}). Measures how much the hidden-test
# score depends on which 16 test examples happen to be scored.
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
rt_begin
for d in 0,1 2,3 4,5 6,7; do
  rt_reset
  rt_place_reference "$d"
  rt_hidden_test "$HERE/draw_${d/,/}"
done
