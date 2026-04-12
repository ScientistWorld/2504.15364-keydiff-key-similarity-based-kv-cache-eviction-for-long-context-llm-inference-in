#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# All Python packages (torch, transformers, numpy, etc.) are pre-installed
# in /home/user/lib/python3.12/site-packages/ on GPFS and bind-mounted
# into the container. PYTHONPATH is set in container.def %environment.
#
# We install sympy here (not in container.def %post) because sympy is
# needed by torch. Since sympy is installed at job startup, torch's
# subprocesses will find it via the normal Python path.

set -e

# Install sympy and mpmath into the container's default Python path.
# This ensures torch subprocesses can find sympy without PYTHONPATH.
python3.12 -m pip install --break-system-packages --quiet sympy mpmath

echo "Setup complete."