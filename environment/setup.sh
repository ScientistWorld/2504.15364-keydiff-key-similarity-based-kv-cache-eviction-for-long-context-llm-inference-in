#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# All Python packages (torch, transformers, numpy, etc.) are pre-installed
# in /home/user/lib/python3.12/site-packages/ on GPFS. This directory is
# bind-mounted into the container at runtime via the workspace mount.
#
# We add it to PYTHONPATH so Python can find all packages.
# The --cleanenv flag in the job clears env vars, but this script sets
# PYTHONPATH in a way that persists for the job duration.

set -e

# CRITICAL: Add workspace site-packages to PYTHONPATH so Python finds
# torch, transformers, numpy, sympy, etc. These packages are pre-installed
# on GPFS at /home/user/lib/python3.12/site-packages/ and bind-mounted
# into the container at runtime.
export PYTHONPATH="/home/user/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:${PYTHONPATH}"

echo "PYTHONPATH=$PYTHONPATH"

# Verify critical packages are importable with this PYTHONPATH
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
