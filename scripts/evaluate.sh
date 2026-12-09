#!/bin/bash
# Standard evaluation entry point: scores method/policy.py on the train split
# (scoring/scores_train.json) and, when the hidden test is present, on the test split
# (scoring/scores_test.json). See scripts/evaluate_train.sh / scripts/evaluate_test.sh.
set -euo pipefail
cd /home/user
bash /home/user/scripts/evaluate_train.sh
if [ -f /home/user/eval/test/evaluate.py ]; then
    bash /home/user/scripts/evaluate_test.sh
fi
