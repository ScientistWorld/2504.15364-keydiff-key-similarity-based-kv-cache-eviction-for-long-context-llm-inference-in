#!/bin/bash
# Packages are pre-installed in /dev/shm (primary) with fallback to /home/user/lib/.
# No downloads needed at container build time.
set -e

export PYTHONPATH="/dev/shm/python-packages:/home/user/lib/python3.12/site-packages:$PYTHONPATH"
