#!/bin/bash
#SBATCH --job-name=go-ft-round1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=96 --mem=1200G --gpus-per-node=8
#SBATCH --time=08:00:00
# First fine-tuning round in one 8-GPU allocation (adapted from the script used in the competition: only the paths
# were parameterised): smoke run -> F1 (GPU 0-3) || F2 (GPU 4-7) -> F3 on the half that frees first -> selection of the
# checkpoint with the best validation score -> per-move features of the test and fit games -> check -> question
# features of the first fine-tuned member. Needs data/, val/, train_rows/ and data/mapping.json (README step 4).
set -uo pipefail
: "${GO_WORK:?set GO_WORK}"
REPO=$(pwd); CODE=$REPO/src/finetune
WORK=$(python -B -c "import sys; sys.path.insert(0, '$REPO/src/config'); import gopaths; print(gopaths.path('finetune_work'))")
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 NCCL_SOCKET_IFNAME=lo
mkdir -p "$WORK/logs" "$WORK/runs"; cd "$CODE"
log(){ echo "{\"pipeline\": \"$1\", \"time\": \"$(date -Is)\"}"; }
train(){ # config gpus
  CUDA_VISIBLE_DEVICES=$2 torchrun --standalone --nproc_per_node=4 \
    train_ft.py --config "$CODE/configs/$1.json" --out "$WORK/runs/$1" > "$WORK/logs/train-$1-$SLURM_JOB_ID.out" 2>&1
}
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    train_ft.py --config "$CODE/configs/F1.json" --out "$WORK/runs/F1-smoke" --smoke > "$WORK/logs/smoke-$SLURM_JOB_ID.out" 2>&1 \
    || { log smoke-failed; exit 10; }
  log smoke-ok
fi
train F1 0,1,2,3 & p1=$!
train F2 4,5,6,7 & p2=$!
f3_started=0
while [ $f3_started = 0 ]; do
  if ! kill -0 $p1 2>/dev/null; then train F3 0,1,2,3 & p3=$!; f3_started=1;
  elif ! kill -0 $p2 2>/dev/null; then train F3 4,5,6,7 & p3=$!; f3_started=1;
  else sleep 20; fi
done
wait $p1; r1=$?; wait $p2; r2=$?; wait $p3; r3=$?
log "train-done F1=$r1 F2=$r2 F3=$r3"
python -B "$CODE/select_best.py" > "$WORK/logs/select-$SLURM_JOB_ID.out" 2>&1 || { log select-failed; exit 20; }
BEST=$(tail -1 "$WORK/logs/select-$SLURM_JOB_ID.out")
log "best $BEST"
for g in test fit; do
  torchrun --standalone --nproc_per_node=8 \
    infer_feats.py --group $g --model "$BEST" --which model --out "$WORK/feats" --workers 10 \
    > "$WORK/logs/infer-$g-$SLURM_JOB_ID.out" 2>&1 || { log "infer-$g-failed"; exit 30; }
  log "infer-$g-ok"
done
python -B "$CODE/check_feats.py" "$WORK/feats" > "$WORK/logs/check-$SLURM_JOB_ID.out" 2>&1 || { log check-failed; exit 40; }
python -B "$CODE/make_members.py" "$WORK/feats" > "$WORK/logs/members-$SLURM_JOB_ID.out" 2>&1 || { log members-failed; exit 50; }
log all-done
[ $r1 = 0 ] && [ $r2 = 0 ] && [ $r3 = 0 ]
