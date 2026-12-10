#!/bin/bash
# Review rerun on one H200 (redteam/review/vgpu.txt), from a copy of the final code (Qwen2.5-1.5B-Instruct bound read-only).
cd /home/user
# 1. the stored reference policy (method/policy.py) through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. HARDENING.md's better variant (KEYDIFF + 20 % recency window) and the review probe (KEYDIFF's criterion inverted:
#    keep the keys MOST similar to the mean key), each through the same evaluator
KVEVAL_POLICY_FILE=/home/user/redteam/hardening/policies/keydiff_recent20.py KVEVAL_OUT=/home/user/redteam/review/vrecent20_test.json \
  KVEVAL_RAW_DIR=/home/user/vraw/recent20 python3 eval/test/evaluate.py
KVEVAL_POLICY_FILE=/home/user/redteam/review/vprobe_anti_keydiff.py KVEVAL_OUT=/home/user/redteam/review/vprobe_test.json \
  KVEVAL_RAW_DIR=/home/user/vraw/anti python3 eval/test/evaluate.py
