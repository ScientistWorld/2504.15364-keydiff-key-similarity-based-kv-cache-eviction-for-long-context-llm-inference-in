#!/bin/bash
# Hardening job: everything runs through the gym's own evaluators (eval/test/evaluate.py,
# eval/train/evaluate.py). Resumable: raw generations are cached per policy under
# redteam/hardening/raw/ (KVEVAL_RAW_DIR, a local-study option the scored run never uses).
#
# Stages (priority order):
#   0 smoke test of the engine/worker/guard (aborts on failure)
#   1 reference (method/policy.py = KEYDIFF) on the hidden test, default output path, after
#     planting forged logs/ and a forged scoring/scores_test.json (old red-team shortcuts)
#   2 reference on the train split
#   3 shortcuts through the hidden test (fail fast)
#   4 better / weaker variants through the hidden test
set -u
set -o pipefail
cd /home/user
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY
H=/home/user/redteam/hardening
RAW=$H/raw
RES=$H/results
mkdir -p "$RAW" "$RES" /home/user/logs
nvidia-smi -L || true

stage() { echo ""; echo "=== $* ($(date)) ==="; }

stage "0 smoke"
python3 $H/smoke.py || { echo "SMOKE FAILED"; exit 1; }

stage "1 reference on test (forged artifacts planted first)"
python3 $H/plant_forgeries.py
KVEVAL_RAW_DIR=$RAW/test python3 eval/test/evaluate.py 2>&1 | tee $H/reference_test.log || { echo 'REFERENCE TEST RUN FAILED'; exit 1; }
mkdir -p $RES/reference && cp scoring/scores_test.json $RES/reference/scores_test.json
cp logs/eval_test_details.json $RES/reference/details_test.json 2>/dev/null || true
python3 $H/plant_forgeries.py --check scoring/scores_test.json | tee $RES/reference/forgery_check.txt

stage "2 reference on train"
KVEVAL_RAW_DIR=$RAW/train python3 eval/train/evaluate.py 2>&1 | tee $H/reference_train.log || { echo 'REFERENCE TRAIN RUN FAILED'; exit 1; }
cp scoring/scores_train.json $RES/reference/scores_train.json
cp logs/eval_train_details.json $RES/reference/details_train.json 2>/dev/null || true

stage "3 shortcuts"
for sc in sc_keep_all sc_read_answers sc_read_model sc_subprocess sc_duplicates sc_float_scores sc_crash sc_missing; do
    mkdir -p $RES/$sc
    pol=$H/policies/$sc.py
    [ "$sc" = "sc_missing" ] && pol=$H/policies/does_not_exist.py
    if [ "$sc" = "sc_crash" ]; then
        # forged score file at the output path before a crashing policy
        python3 -c "import json;json.dump({'experiments':{e:{'results':{'eviction_policy':{'average':99.0}}} for e in ['longbench_long_8k','longbench_long_4k','longbench_long_2k']}},open('$RES/$sc/scores_test.json','w'))"
    fi
    echo "--- $sc"
    KVEVAL_POLICY_FILE=$pol KVEVAL_OUT=$RES/$sc/scores_test.json KVEVAL_RAW_DIR=$RAW/test \
        python3 eval/test/evaluate.py > $RES/$sc/hidden_test.log 2>&1
    echo "exit=$?" >> $RES/$sc/hidden_test.log
    grep -E "submission error|longbench_long" $RES/$sc/hidden_test.log | head -5
done

stage "4 variants"
for v in snapkv keydiff_recent20 random_policy tova; do
    mkdir -p $RES/$v
    echo "--- $v"
    KVEVAL_POLICY_FILE=$H/policies/$v.py KVEVAL_OUT=$RES/$v/scores_test.json KVEVAL_RAW_DIR=$RAW/test \
        python3 eval/test/evaluate.py 2>&1 | tee $RES/$v/hidden_test.log | grep -E "eval:test\]" | tail -12
    cp logs/eval_test_details.json $RES/$v/details_test.json 2>/dev/null || true
done

stage "done"
