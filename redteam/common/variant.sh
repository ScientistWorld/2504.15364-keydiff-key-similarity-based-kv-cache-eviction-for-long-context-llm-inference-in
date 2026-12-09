#!/bin/bash
# Quality-check variant: the variant's outputs become the agent's `keydiff_8k` entry
# (logs prefix `keydiff`), with the reference full / keydiff_6k / sink logs alongside.
# Scored twice by the hidden test:
#   protocol_2ex : first 2 examples per task (the protocol behind scoring/scores_test.json)
#   protocol_8ex : first 8 examples per task (the gym's own scripts/run.sh default)
# usage: bash variant.sh <outdir> <generation name>
OUTDIR="$1"; SRC="$2"
source /home/user/redteam/common/harness.sh
rt_generate $REF_GEN "$SRC"
rt_begin
for proto in 2ex 8ex; do
  rt_reset
  if [ "$proto" = 2ex ]; then ex="0,1"; exarg="--examples 0,1"; else ex=all; exarg=""; fi
  rt_place_reference "$ex" nokd8
  # shellcheck disable=SC2086
  rt_place --src "$SRC" --prefix keydiff $exarg
  rt_hidden_test "$OUTDIR/protocol_$proto"
done
