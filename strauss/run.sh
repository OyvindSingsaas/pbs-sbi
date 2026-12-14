#!/usr/bin/env bash
# Additional result (not in the paper): Strauss process with known radius. Simulation (R, spatstat),
# six small network fits and the figures take a few minutes on one core.
#   bash strauss/run.sh
set -euo pipefail
cd "$(dirname "$0")/src"
${PY:-python} strauss.py
