#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# All Python packages (torch, transformers, numpy, etc.) are pre-installed
# in /home/user/lib/python3.12/site-packages/ on GPFS and bind-mounted
# into the container. PYTHONPATH is set in container.def %environment.
#
# We install sympy and mpmath here (not in container.def %post) because:
# - pip/uv in %post runs under fakeroot which can cause issues
# - setup.sh runs in the actual container environment at job startup
# - sympy is needed by torch (via torch.fx.experimental.symbolic_shapes)

set -e

# Install sympy and mpmath into Python's default site-packages
# This ensures torch subprocesses can find sympy (no PYTHONPATH needed)
/usr/bin/python3.12 -m pip install --quiet sympy mpmath

echo "Setup complete."