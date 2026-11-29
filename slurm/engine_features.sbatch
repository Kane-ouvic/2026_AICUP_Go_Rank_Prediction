#!/bin/bash
#SBATCH --job-name=go-engine
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=96 --mem=400G --gpus-per-node=8
#SBATCH --time=06:00:00
# Per-move HumanSL features of both players under 17 rank profiles (KataGo analysis engine, maxVisits = 1).
#   sbatch --export=ALL,GROUPS=test,fit,expand,expand2 slurm/engine_features.sbatch
# One worker per GPU, 4 engines per GPU; 12 CPU cores per GPU. Several jobs may work on the same groups at the same
# time and a resubmitted job resumes (finished shards are skipped). We measured 6.5k-8.0k queries per second per GPU;
# the six groups are 1.43 billion queries.
set -euo pipefail
: "${GO_WORK:?set GO_WORK}"
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -B src/engine_features/extract.py --groups "${GROUPS:-test,fit,expand,expand2,expand3,expand4}" \
    --engines-per-gpu 4 --parsers 1 --threads 96 --batch 64 --servers 1 --max-inflight 16000 \
    --extra nodeTableShardsPowerOfTwo=8,subtreeValueBiasTableNumShards=256 ${ARGS:-}
