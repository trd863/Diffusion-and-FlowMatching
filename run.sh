#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON="${PYTHON:-python}"
mkdir -p logs
for d in moons checker; do
 for s in 11 22 33; do
  "$PYTHON" -u src/experiment.py train --dataset "$d" --seed "$s" | tee "logs/train_${d}_${s}.log"
 done
done
"$PYTHON" -u src/experiment.py eval | tee logs/eval.log
"$PYTHON" -u src/markov_diagnostic.py | tee logs/markov_diagnostic.log
