#!/bin/bash
# Hardening job 2 (temporary): checks of the hardened worker, then the final end-to-end
# reproduction through scripts/evaluate_test.sh and scripts/evaluate_train.sh.
# Restored to the plain reproduction after the job.
set -euo pipefail
cd /home/user
bash /home/user/redteam/hardening/run_final.sh
