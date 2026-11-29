#!/bin/bash
#SBATCH --job-name=go-heads
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=190G --gpus-per-node=1
#SBATCH --time=04:00:00
# Question-level heads and pools, one stage per job (one GPU, 12 cores; the stages start their heads in parallel):
#   sbatch --export=ALL,STAGE="pipeline_round1.py caches" slurm/heads.sbatch     # synthetic tests + fit / test caches
#   sbatch --export=ALL,STAGE="pipeline_round1.py g1g2"   slurm/heads.sbatch     # about 1 h 25 min
#   sbatch --export=ALL,STAGE="pipeline_round1.py g3"     slurm/heads.sbatch     # about 1 h 35 min
#   sbatch --export=ALL,STAGE="pipeline_round2.py main"   slurm/heads.sbatch     # about 1 h 25 min
#   sbatch --export=ALL,STAGE="pipeline_round2b.py"       slurm/heads.sbatch     # about 5 min
set -euo pipefail
: "${GO_WORK:?set GO_WORK}" "${STAGE:?set STAGE}"
export TMPDIR=${TMPDIR:-$GO_WORK/runtime/$SLURM_JOB_ID}; mkdir -p "$TMPDIR"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd src/heads
python -B $STAGE
