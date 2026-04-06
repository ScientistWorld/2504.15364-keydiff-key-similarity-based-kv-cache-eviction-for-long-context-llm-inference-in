#!/bin/bash
# All Python packages are pre-installed in /home/user/lib/python3.12/site-packages/
# (on host's /dev/shm tmpfs is also available as fallback).
set -e
export PYTHONPATH="/home/user/lib/python3.12/site-packages:/dev/shm/python-packages:$PYTHONPATH"
