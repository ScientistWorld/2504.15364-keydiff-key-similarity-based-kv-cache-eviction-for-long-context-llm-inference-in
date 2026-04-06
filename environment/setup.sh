#!/bin/bash
# All Python packages are pre-installed in /dev/shm/python-packages (on host's /dev/shm tmpfs).
# The container mounts host's /dev/shm automatically, making packages accessible.
set -e
export PYTHONPATH="/dev/shm/python-packages:$PYTHONPATH"
