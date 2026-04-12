#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# All Python packages (torch, transformers, numpy, etc.) are pre-installed
# in /home/user/lib/python3.12/site-packages/ on GPFS, bind-mounted via
# the overlay. sympy and mpmath are installed in the container's default
# Python path (/usr/local/lib/python3.12/dist-packages/).
#
# This script is a no-op: packages are already in the container image.
# Kept for compatibility with the job runner.
echo "Setup complete (packages in container image)."
