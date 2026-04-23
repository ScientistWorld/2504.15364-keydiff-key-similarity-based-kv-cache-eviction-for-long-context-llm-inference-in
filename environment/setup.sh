#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# This CPU-only rescore job only reads existing JSON outputs and uses stdlib
# scorers with built-in fallbacks, so no runtime package installation is needed.

set -e

exit 0
