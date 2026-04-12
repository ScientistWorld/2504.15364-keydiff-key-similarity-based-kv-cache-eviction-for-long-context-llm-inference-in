#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# All Python packages (torch, transformers, sympy, etc.) are pre-installed
# in /home/user/lib/python3.12/site-packages/ on the overlay and bind-mounted.
# PYTHONPATH is set in run.sh and container.def %environment.

set -e

echo "Setup complete (packages in overlay)."