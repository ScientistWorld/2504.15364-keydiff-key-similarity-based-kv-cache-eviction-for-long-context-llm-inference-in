#!/bin/bash
# Bundled audit job: GPU generation first (resumable), then every check / variant / shortcut
# through the unmodified hidden test, then the summary table.
cd /home/user
bash /home/user/redteam/generate_outputs.sh
for d in /home/user/redteam/*/; do
  [ -f "$d/run.sh" ] || continue
  echo "=== $(basename "$d")"
  bash "$d/run.sh"
done
python3 /home/user/redteam/summarize.py
