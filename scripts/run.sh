#!/bin/bash
# Hardening job (temporary): reference + shortcuts + variants through the hidden test.
# Restored to the plain reproduction after the job.
set -euo pipefail
cd /home/user
bash /home/user/redteam/hardening/run_hardening.sh
