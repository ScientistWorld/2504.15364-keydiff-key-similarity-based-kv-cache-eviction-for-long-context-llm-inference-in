#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# Install lightweight evaluation dependencies if they are missing.
# The main model stack may already be present in the shared overlay.

set -e

if python3.12 - <<'PY'
mods = ["rouge", "jieba", "fuzzywuzzy", "sympy"]
for mod in mods:
    __import__(mod)
print("Evaluation dependencies already available.")
PY
then
    :
else
    uv pip install --system rouge jieba fuzzywuzzy python-Levenshtein sympy
fi

echo "Setup complete."
