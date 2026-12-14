#!/usr/bin/env bash
# Section 4, Figure fig:geyer: Strauss and Geyer saturation, linear reconstruction of the sufficient
# statistic. Simulation (R, spatstat Metropolis-Hastings) takes about 15 minutes on CORES cores.
#   bash geyer/run.sh
set -euo pipefail
cd "$(dirname "$0")/src"
export CORES=${CORES:-4}
${PY:-python} readout.py
