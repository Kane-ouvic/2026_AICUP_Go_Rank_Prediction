#!/bin/bash
#SBATCH --job-name=go-ft-xfit
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=96 --mem=1500G --gpus-per-node=8
#SBATCH --time=12:00:00
# Cross-fitted fine-tuning, one job per half (adapted from the script used in the competition: only the paths were
# parameterised):   sbatch --export=ALL,HALF=1 slurm/finetune_crossfit.sbatch ;  sbatch --export=ALL,HALF=2 ...
# Trains model M$HALF on the players of that half (8-GPU DDP, the F2 recipe) and computes the per-move features of
# every group; the job that finishes a group second merges the two models' outputs into feats_xfit/<group>.
# Needs data/xfit_split.json and data/xfit_allowed.npz (python src/finetune/xfit_prep.py).
set -uo pipefail
: "${GO_WORK:?set GO_WORK}" "${HALF:?set HALF to 1 or 2}"
J=$HALF; TAG=M$J; OTHER=M$((3 - J))
REPO=$(pwd); CODE=$REPO/src/finetune
WORK=$(python -B -c "import sys; sys.path.insert(0, '$REPO/src/config'); import gopaths; print(gopaths.path('finetune_work'))")
GROUPS_TODO=${GROUPS_TODO:-"test fit expand expand2 expand3 expand4"}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export NCCL_SOCKET_IFNAME=lo     # single node: bootstrap over loopback
mkdir -p "$WORK/logs" "$WORK/runs"; cd "$CODE"
log(){ echo "{\"xfit\": \"$1\", \"tag\": \"$TAG\", \"time\": \"$(date -Is)\"}"; }
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  torchrun --standalone --nproc_per_node=8 train_ft.py --config "$CODE/configs/X$J.json" --out "$WORK/runs/X$J" \
    > "$WORK/logs/train-X$J-$SLURM_JOB_ID.out" 2>&1 || { log train-failed; exit 10; }
  log train-done
fi
MODEL=$(ls "$WORK/runs/X$J"/model_step*.pt | sort | tail -1)      # the last checkpoint is used
log "model $MODEL"
for G in $GROUPS_TODO; do
  if [ ! -f "$WORK/feats_xfit_stage/$G/$TAG/_done.json" ]; then
    torchrun --standalone --nproc_per_node=8 infer_xfit.py --group "$G" --tag "$TAG" --model "$MODEL" \
      > "$WORK/logs/xfit-$G-$TAG-$SLURM_JOB_ID.out" 2>&1 || { log "stage-$G-failed"; exit 20; }
  fi
  log "stage-$G-done"
  if [ -f "$WORK/feats_xfit_stage/$G/$OTHER/_done.json" ] && mkdir "$WORK/feats_xfit_stage/$G/.merge_lock" 2>/dev/null; then
    python -B "$CODE/merge_xfit.py" --group "$G" --workers 16 > "$WORK/logs/merge-$G-$SLURM_JOB_ID.out" 2>&1 \
      && log "merge-$G-done" || log "merge-$G-failed" &
  fi
done
wait
log all-done
