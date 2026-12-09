#!/bin/bash
# TEMPORARY (red-team audit job; restored with git at the end of the iteration).
# GPU generation of the reference + variant outputs, then every redteam/<name>/run.sh through the
# unmodified hidden test, then redteam/summary.md.
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee /home/user/redteam/job_gpu.txt
bash /home/user/redteam/run_all.sh 2>&1 | tee /home/user/redteam/job_output.log
