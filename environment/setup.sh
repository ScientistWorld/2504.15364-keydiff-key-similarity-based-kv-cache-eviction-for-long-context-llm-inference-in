#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# All Python packages (torch, transformers, numpy, etc.) are pre-installed
# in /home/user/lib/python3.12/site-packages/ on GPFS and bind-mounted
# into the container. PYTHONPATH is set in container.def %environment.
#
# We install uv, sympy, and mpmath here because:
# - container.def %post runs under fakeroot (pip/curl broken there)
# - setup.sh runs in the actual container environment at job startup
# - setup.sh has internet access to download packages

set -e

# Install uv (fast package manager)
/usr/bin/python3.12 -m pip install --break-system-packages uv

# Install sympy and mpmath (needed by torch's symbolic_shapes module)
/usr/bin/python3.12 -m pip install --break-system-packages sympy mpmath

echo "Setup complete."