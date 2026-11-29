#!/bin/bash
#SBATCH --job-name=go-final
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --gpus-per-node=1
#SBATCH --time=00:20:00
# Final step: pool the 14 member posteriors and write submission.csv (about 40 seconds).
set -euo pipefail
: "${GO_WORK:?set GO_WORK}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -B src/pipeline/make_submission.py --config configs/final_system.json ${ARGS:-}
