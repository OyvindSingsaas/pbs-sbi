#!/usr/bin/env bash
# Section 4, Figure fig:bs and the classifier accuracies quoted in the text. A few minutes on one core.
#   bash baddeley_silverman/run.sh
set -euo pipefail
cd "$(dirname "$0")/src"
${PY:-python} bs.py
