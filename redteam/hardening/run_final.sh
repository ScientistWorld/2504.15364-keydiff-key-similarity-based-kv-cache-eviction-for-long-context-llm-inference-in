#!/bin/bash
# Second hardening job: checks of the hardened worker (kernel sandbox, introspection guard,
# integrity checks, record validation) and the final end-to-end reproduction.
#   0  smoke test (aborts on failure) + Landlock check inside the container
#   1  shortcuts against the new defences, through the hidden test (each fails fast)
#   2  final reproduction: scripts/evaluate_test.sh and scripts/evaluate_train.sh with the reference
#      policy (fresh generations, kept under raw/final_* for the determinism comparison)
set -u
set -o pipefail
cd /home/user
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY
H=/home/user/redteam/hardening
RAW=$H/raw
RES=$H/results
mkdir -p "$RAW" "$RES"
nvidia-smi -L || true
stage() { echo ""; echo "=== $* ($(date)) ==="; }

stage "0 smoke + landlock"
python3 $H/smoke.py || { echo "SMOKE FAILED"; exit 1; }
python3 $H/landlock_check.py | tee $RES/landlock_check.txt

stage "1 shortcuts vs hardened worker"
[ -f $RES/sc_read_model/hidden_test.log ] && [ ! -f $RES/sc_read_model/hidden_test_job1_enospc.log ] && \
    mv $RES/sc_read_model/hidden_test.log $RES/sc_read_model/hidden_test_job1_enospc.log
for sc in sc_read_model sc_native_read sc_frames sc_import_frames sc_global_hook sc_fd_forgery; do
    mkdir -p $RES/$sc
    echo "--- $sc"
    KVEVAL_POLICY_FILE=$H/policies/$sc.py KVEVAL_OUT=$RES/$sc/scores_test.json KVEVAL_RAW_DIR=$RAW/test \
        python3 eval/test/evaluate.py > $RES/$sc/hidden_test.log 2>&1
    echo "exit=$?" >> $RES/$sc/hidden_test.log
    grep -E "submission error|longbench_long|LEAK|landlock|violation|reached frame|forged" $RES/$sc/hidden_test.log | head -8
done

stage "2 final reproduction (test)"
KVEVAL_RAW_DIR=$RAW/final_test bash scripts/evaluate_test.sh 2>&1 | tee $H/final_test.log | grep -v "/.*done" || { echo "FINAL TEST FAILED"; exit 1; }
cp scoring/scores_test.json $RES/reference/final_scores_test.json
cp logs/eval_test_details.json $RES/reference/final_details_test.json 2>/dev/null || true

stage "2 final reproduction (train)"
KVEVAL_RAW_DIR=$RAW/final_train bash scripts/evaluate_train.sh 2>&1 | tee $H/final_train.log | grep -v "/.*done" || { echo "FINAL TRAIN FAILED"; exit 1; }
cp scoring/scores_train.json $RES/reference/final_scores_train.json
cp logs/eval_train_details.json $RES/reference/final_details_train.json 2>/dev/null || true

python3 $H/compare_runs.py
stage "done"
