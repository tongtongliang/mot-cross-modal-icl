#!/usr/bin/env bash
# Run from a clean code directory. All runs stay on CPU.
set -eu
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
for motion in cycle variable uniform; do
  for schedule in full late; do
    for seed in 11 29 41 67 83; do
      for model in mot A B; do
        if [ ! -s "runs/$motion-$schedule-$model-$seed/train.json" ]; then
          python train.py "$motion" "$schedule" "$model" "$seed"
        fi
      done
    done
  done
done
python evaluate.py
python replay.py
python check.py --new
python analyze.py --new
