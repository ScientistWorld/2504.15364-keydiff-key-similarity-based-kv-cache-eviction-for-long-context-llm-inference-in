#!/bin/bash
# Setup script — runs at job startup inside the container.
#
# Runtime dependencies are provided by the base environment and workspace
# overlay. Evaluation metrics include stdlib fallbacks, so this script stays
# fast and avoids job-startup timeouts from optional package installs.

set -e

echo "Setup complete."
