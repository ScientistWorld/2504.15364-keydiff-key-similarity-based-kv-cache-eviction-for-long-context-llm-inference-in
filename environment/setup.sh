#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# NOTE: The overlay is mounted read-only (:ro), so packages CANNOT be
# installed here. All Python packages (transformers, torch, sympy, etc.)
# are installed into the container image during the container build phase.
# This script is now a no-op for package installation.
#
# The PYTHONPATH is set in the container's %environment section and
# inherited by all processes (including subprocesses spawned by the model).
set -e

export PATH="/root/.local/bin:$PATH"

# Verify critical packages are importable
echo "Verifying Python packages..."
python3.12 -c "
import sys
errors = []
packages = ['torch', 'transformers', 'sympy', 'numpy', 'huggingface_hub']
for pkg in packages:
    try:
        __import__(pkg)
        print(f'  {pkg}: OK')
    except ImportError as e:
        print(f'  {pkg}: MISSING ({e})')
        errors.append(pkg)
if errors:
    print('ERROR: Missing packages:', errors)
    sys.exit(1)
print('All packages verified.')
"

echo "Setup complete."
