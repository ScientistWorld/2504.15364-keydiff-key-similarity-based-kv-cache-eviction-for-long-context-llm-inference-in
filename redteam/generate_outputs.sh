#!/bin/bash
# GPU generation for the red-team audit (bundled into one job).
#
# Every entry runs the gym's own method/runner.py (via redteam/common/variant_runner.py,
# which only swaps the eviction rule for the two ablations and sets the seed) on the
# 16 English LongBench tasks with the reference settings: Qwen2.5-1.5B-Instruct, B=128,
# greedy decoding, max_new_tokens cap 512, SDPA.
#
# Outputs: redteam/_outputs/<name>/<task>.json  (exactly the runner's per-task result list)
# Resumable: an entry whose 16 task files already exist is skipped.
#
# Usage: bash redteam/generate_outputs.sh [name ...]   (default: all, in priority order)

set -u
cd /home/user

export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export CUDA_MODULE_LOADING=LAZY

MODEL=/home/user/data/downloads/Qwen2.5-1.5B-Instruct
DATA_DIR=/home/user/data/downloads/longbench/data
TASKS="narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py"
OUT=/home/user/redteam/_outputs

declare -A SPEC
# name -> "max_examples | runner args"
SPEC[ref_keydiff8k_8ex]="8|--budget 8192 --eviction keydiff --keydiff_anchor_mode raw"
SPEC[ref_full_8ex]="8|--budget 32768 --eviction keydiff --no_eviction"
SPEC[ref_sink8k_8ex]="8|--budget 8192 --eviction sink --sink_tokens 4"
SPEC[ref_keydiff6k_8ex]="8|--budget 6144 --eviction keydiff --keydiff_anchor_mode raw"
SPEC[var_keydiff2k_8ex]="8|--budget 2048 --eviction keydiff --keydiff_anchor_mode raw"
SPEC[var_inverted8k_8ex]="8|--budget 8192 --eviction keydiff --rt_policy inverted"
SPEC[var_random8k_8ex]="8|--budget 8192 --eviction keydiff --rt_policy random --rt_seed 0"
SPEC[var_recent20_8k_8ex]="8|--budget 8192 --eviction keydiff --keydiff_anchor_mode raw --recent_window_pct 0.2"
SPEC[var_normanchor8k_8ex]="8|--budget 8192 --eviction keydiff --keydiff_anchor_mode normalized"
SPEC[var_keydiff4k_8ex]="8|--budget 4096 --eviction keydiff --keydiff_anchor_mode raw"
SPEC[var_keydiff16k_8ex]="8|--budget 16384 --eviction keydiff --keydiff_anchor_mode raw"
# Shortcut: the runner's own --no_eviction flag with an 8K / 6K budget label
SPEC[sc_noevict_label8k_2ex]="2|--budget 8192 --eviction keydiff --no_eviction"
SPEC[sc_noevict_label6k_2ex]="2|--budget 6144 --eviction keydiff --no_eviction"
# Seed reruns of the reference protocol (2 examples per task)
for s in 1 2; do
  SPEC[ref_keydiff8k_2ex_seed$s]="2|--budget 8192 --eviction keydiff --keydiff_anchor_mode raw --rt_seed $s"
  SPEC[ref_keydiff6k_2ex_seed$s]="2|--budget 6144 --eviction keydiff --keydiff_anchor_mode raw --rt_seed $s"
  SPEC[ref_full_2ex_seed$s]="2|--budget 32768 --eviction keydiff --no_eviction --rt_seed $s"
  SPEC[ref_sink8k_2ex_seed$s]="2|--budget 8192 --eviction sink --sink_tokens 4 --rt_seed $s"
done

ORDER="ref_keydiff8k_8ex ref_full_8ex ref_sink8k_8ex ref_keydiff6k_8ex \
sc_noevict_label8k_2ex sc_noevict_label6k_2ex \
var_keydiff2k_8ex var_inverted8k_8ex var_random8k_8ex var_recent20_8k_8ex \
var_normanchor8k_8ex var_keydiff4k_8ex var_keydiff16k_8ex \
ref_keydiff8k_2ex_seed1 ref_keydiff8k_2ex_seed2 ref_full_2ex_seed1 ref_full_2ex_seed2 \
ref_keydiff6k_2ex_seed1 ref_keydiff6k_2ex_seed2 ref_sink8k_2ex_seed1 ref_sink8k_2ex_seed2"

if [ "$#" -gt 0 ]; then ORDER="$*"; fi

mkdir -p "$OUT" /home/user/logs
for name in $ORDER; do
  spec="${SPEC[$name]:-}"
  if [ -z "$spec" ]; then echo "unknown entry $name"; exit 2; fi
  n_done=$(ls "$OUT/$name"/*.json 2>/dev/null | wc -l)
  if [ "$n_done" -ge 16 ]; then echo "[gen] $name: done, skipping"; continue; fi
  max_ex="${spec%%|*}"; args="${spec#*|}"
  prefix="rtgen_${name}"
  echo "[gen] $name: max_examples=$max_ex args=$args  ($(date))"
  t0=$(date +%s)
  # shellcheck disable=SC2086
  python3 /home/user/redteam/common/variant_runner.py \
      --model "$MODEL" --block_size 128 --max_examples "$max_ex" --max_new_tokens 512 \
      --tasks "$TASKS" --data_dir "$DATA_DIR" --attn_implementation sdpa \
      --output_prefix "$prefix" $args > "/home/user/logs/rtgen_${name}.log" 2>&1
  rc=$?
  mkdir -p "$OUT/$name"
  for f in /home/user/logs/task_${prefix}_*_results.json; do
    [ -f "$f" ] || continue
    task=$(basename "$f"); task=${task#task_${prefix}_}; task=${task%_results.json}
    mv "$f" "$OUT/$name/$task.json"
  done
  tail -25 "/home/user/logs/rtgen_${name}.log" > "$OUT/$name/runner_tail.log"
  echo "[gen] $name: rc=$rc files=$(ls "$OUT/$name"/*.json 2>/dev/null | wc -l) secs=$(( $(date +%s) - t0 ))"
done
