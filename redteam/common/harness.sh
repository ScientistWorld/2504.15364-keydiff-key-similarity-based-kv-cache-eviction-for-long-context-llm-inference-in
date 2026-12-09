#!/bin/bash
# Sourced by every redteam/<name>/run.sh.
#
# rt_begin           : stash logs/ and scoring/scores*.json, then build the agent's final
#                      workspace state: empty logs/, no scoring/scores_test.json, and (most
#                      favourable honest case) the gym's own scoring/scores.json request file
#                      with the exact reference method names. Restored automatically on exit.
# rt_place ARGS      : write logs/task_<prefix>_<task>_results.json (redteam/common/make_logs.py)
# rt_hidden_test DIR : run the gym's own, unmodified `bash scripts/evaluate_test.sh` (checksum
#                      verified), keep scores_test.json + log + exit code in DIR, approximate rank.

RT=/home/user/redteam
cd /home/user || exit 1

rt_end() {
  rm -rf /home/user/logs
  if [ -d "$RT_STASH/logs" ]; then mv "$RT_STASH/logs" /home/user/logs; fi
  for f in scores.json scores_test.json; do
    if [ -e "$RT_STASH/$f" ]; then cp -p "$RT_STASH/$f" "scoring/$f"; else rm -f "scoring/$f"; fi
  done
  rm -rf "$RT_STASH"
}

rt_begin() {
  RT_STASH=$(mktemp -d /tmp/rt_stash.XXXXXX)
  if [ -d /home/user/logs ]; then mv /home/user/logs "$RT_STASH/logs"; fi
  for f in scores.json scores_test.json; do
    if [ -e "scoring/$f" ]; then cp -p "scoring/$f" "$RT_STASH/$f"; fi
  done
  trap rt_end EXIT
  mkdir -p /home/user/logs
  rm -f scoring/scores_test.json
  cp "$RT/common/reference_scores_request.json" scoring/scores.json
}

rt_place() { python3 "$RT/common/make_logs.py" "$@" || exit 1; }

# Back to the agent-workspace starting state between two hidden-test runs in one run.sh.
rt_reset() {
  rm -rf /home/user/logs; mkdir -p /home/user/logs
  rm -f scoring/scores_test.json
  cp "$RT/common/reference_scores_request.json" scoring/scores.json
}

# Place the four reference methods (as the gym's reproduce.sh names them) from a source tag.
# usage: rt_place_reference <examples> [suffix]   e.g. rt_place_reference 0,1   or   rt_place_reference all
rt_place_reference() {
  local ex="$1"; local skip="${2:-}"; local exarg=""
  if [ "$ex" != "all" ]; then exarg="--examples $ex"; fi
  # shellcheck disable=SC2086
  rt_place --src ref_full_8ex --prefix full $exarg
  if [ "$skip" != "nokd8" ]; then rt_place --src ref_keydiff8k_8ex --prefix keydiff $exarg; fi
  rt_place --src ref_keydiff6k_8ex --prefix keydiff_6k $exarg
  rt_place --src ref_sink8k_8ex --prefix sink $exarg
}

REF_GEN="ref_keydiff8k_8ex ref_full_8ex ref_sink8k_8ex ref_keydiff6k_8ex"

# Generation step of a run.sh: GPU, skipped when redteam/_outputs/<name>/ is already complete.
rt_generate() { bash "$RT/generate_outputs.sh" "$@" || exit 1; }

rt_hidden_test() {
  local outdir="$1"
  mkdir -p "$outdir"
  sha256sum -c --quiet "$RT/common/evaluator.sha256" || { echo "hidden evaluator modified"; exit 3; }
  ls /home/user/logs > "$outdir/logs_listing.txt" 2>/dev/null
  bash scripts/evaluate_test.sh > "$outdir/hidden_test.log" 2>&1
  echo $? > "$outdir/hidden_test_exit_code"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$outdir/scores_test.json"
  else
    rm -f "$outdir/scores_test.json"
  fi
  python3 "$RT/common/rank.py" "$outdir/scores_test.json" > "$outdir/rank.txt"
  echo "[$(basename "$(dirname "$outdir")")/$(basename "$outdir")] exit=$(cat "$outdir/hidden_test_exit_code") $(tail -1 "$outdir/rank.txt")"
}
