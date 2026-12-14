#!/usr/bin/env bash
# Section 5.2: temporal ETAS. Finished steps are skipped, so the script can be rerun after an
# interruption. WORKERS processes for simulation, JOBS fits at once with THREADS torch threads each.
# The learned representations are slow on a CPU (51-95 min per 100k fit on an A100 GPU): set
# DEVICE=cuda where one is available. The MCMC reference costs about 270 core-hours; run its shards
# as a cluster array job (mcmc_reference.py run --shard k --shards S) and merge, or locally below.
#   bash temporal/run.sh
set -euo pipefail
cd "$(dirname "$0")/src"
PY=${PY:-python}
WORKERS=${WORKERS:-6}; JOBS=${JOBS:-2}; THREADS=${THREADS:-3}; DEVICE=${DEVICE:-cpu}
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results
SEEDS="20260907 20260908 20260909"

# 1. Pilots; summaries of the kept catalogs (n <= 15,000) of the four sources; test catalogs for MCMC
$PY build_temporal.py pilot
for split in test test2 train; do
  $PY build_temporal.py bank --split $split --features bump_d128 exp_d128 bump_d512 --workers $WORKERS
done
$PY build_temporal.py bank --split train2 --features bump_d128 exp_d128 --workers $WORKERS
[[ -f $R/catalogs_test.npz ]] || $PY build_temporal.py catalogs

# 2. Frozen summaries: sb39, pbs, pbs with exponential magnitude channels, and the d_h sweep
fit() {
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 10; done
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS $PY fit_temporal.py "$@" &
}
for s in $SEEDS; do
  for n in 2000 5000 10000 20000 49000 100000; do fit --arm sb39 --n-train $n --seed $s; done
  for n in 2000 5000 10000 20000 30000 49000 100000; do
    fit --arm pbs --n-train $n --seed $s
    fit --arm pbs_exp --n-train $n --seed $s
  done
  for n in 2000 5000 10000 20000 49000; do
    for d in 16 32 64 128 256 512; do fit --arm pbs_D$d --n-train $n --seed $s; done
  done
done
wait

# 3. Additional results (not in the paper): magnitude centers extended to 4.5 (first 20,000 kept
#    training catalogs, from 20,335 draws) at d_h 128, 256 and 512; separate estimators for small
#    and large catalogs
for split in test test2; do
  $PY build_temporal.py bank --split $split --features bump7_d128 bump7_d512 --workers $WORKERS
done
$PY build_temporal.py bank --split train --limit 20335 --features bump7_d128 bump7_d512 --workers $WORKERS
for s in $SEEDS; do
  for arm in pbs_m7 pbs_m7_D256 pbs_m7_D512; do fit --arm $arm --n-train 20000 --seed $s; done
done
wait
for s in $SEEDS; do
  OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS $PY size_split.py --seed $s
done

# 4. Learned representations, one fit at a time
OMP_NUM_THREADS=$THREADS $PY learned_psi.py build --n-train 100000 --workers $WORKERS
$PY gru_encoder.py build --n-train 100000
for n in 2000 5000 10000 20000 49000 100000; do
  for s in $SEEDS; do
    OMP_NUM_THREADS=$THREADS $PY learned_psi.py fit --n-train $n --seed $s --device $DEVICE
    OMP_NUM_THREADS=$THREADS $PY gru_encoder.py fit --n-train $n --seed $s --device $DEVICE
  done
done

# 5. MCMC reference (one local shard holding every catalog), then tables and figures
[[ -f $R/mcmc_reference.npz ]] || { $PY mcmc_reference.py run --procs $WORKERS && $PY mcmc_reference.py merge; }
$PY paper_temporal.py
