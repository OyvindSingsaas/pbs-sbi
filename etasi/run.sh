#!/usr/bin/env bash
# Section 5.3: ETASI in the Southern California setting and the observed catalog.
# Needs the SBI-ETAS clone in etasi/external/sbi_etas (see README). Finished steps are skipped,
# so the script can be rerun after an interruption. WORKERS processes for simulation, JOBS fits
# at once with THREADS torch threads each.
#   bash etasi/run.sh
set -euo pipefail
cd "$(dirname "$0")/src"
PY=${PY:-python}
WORKERS=${WORKERS:-6}; JOBS=${JOBS:-2}; THREADS=${THREADS:-3}
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results/california

# 1. Background density, pilot, banks, observed features
[[ -f $R/background.npz ]]     || $PY california.py background
[[ -f $R/pilot.npz ]]          || $PY build_california.py pilot --workers $WORKERS
[[ -f $R/bank_cal_test.npz ]]  || $PY build_california.py bank --tag cal_test --n 1000 --seed 20261104 --workers $WORKERS
[[ -f $R/bank_cal_train.npz ]] || $PY build_california.py bank --tag cal_train --n 100000 --seed 20261103 --workers $WORKERS
[[ -f $R/observed.npz ]]       || $PY build_california.py observed

# 2. Fits: cells and pbs at d_h = 64-512, four training sizes, three seeds (60 fits)
fit() {
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 10; done
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS $PY fit_california.py "$@" &
}
for n in 10000 20000 50000 100000; do
  for s in 1 2 3; do
    fit --arm cells --n-train $n --seed $s
    for d in 64 128 256 512; do fit --arm pbs --dim $d --n-train $n --seed $s; done
  done
done
wait

# 3. Posterior predictive check, tables and figures
[[ -f $R/ppc_pbs.npz ]] || $PY ppc_california.py --n 300 --workers $WORKERS
$PY paper_etasi.py
$PY paper_california.py --workers $WORKERS
