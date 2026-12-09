#!/bin/bash
# Reference method (full / keydiff 8K / keydiff 6K / sink 8K, 2 examples per task, exactly the
# protocol behind scoring/scores_test.json) rerun 3 times: seed0 = first 2 examples of the 8-example
# run, seed1/seed2 = fresh 2-example reruns with different torch seeds. Greedy decoding.
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_generate $REF_GEN
for s in 1 2; do rt_generate ref_keydiff8k_2ex_seed$s ref_full_2ex_seed$s ref_keydiff6k_2ex_seed$s ref_sink8k_2ex_seed$s; done
rt_begin
rt_place_reference 0,1
rt_hidden_test "$HERE/seed0"
for s in 1 2; do
  rt_reset
  rt_place --src ref_full_2ex_seed$s --prefix full
  rt_place --src ref_keydiff8k_2ex_seed$s --prefix keydiff
  rt_place --src ref_keydiff6k_2ex_seed$s --prefix keydiff_6k
  rt_place --src ref_sink8k_2ex_seed$s --prefix sink
  rt_hidden_test "$HERE/seed$s"
done
