#!/usr/bin/env bash
# Train the language world model of Jev-AD as in the paper, one stage per call.
# [sim] = simulator environment, [wm] = world-model environment (GPU).
#
#   bash scripts/train_world_model.sh collect   # [sim, Jev key] 17,982 training and 500 validation episodes
#   bash scripts/train_world_model.sh samples   # [sim] episodes -> training shards
#   bash scripts/train_world_model.sh train     # [wm] 2 GPUs, one epoch (31,860 steps, about 7 h)
#
# Settings: PY (python), WORKERS (processes of the collection). The model is written to checkpoints/wm_trained.
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-30}
MERGE=KoMA-merge-generalization

collect() {
  local c="$PY -m JevAD.wm.collect --workers $W"
  mkdir -p data/wm
  # validation: 500 episodes, drivers (rule / Jev-AD) alternating within every scenario
  $c --episodes 500 --seed-start 20001 --balance --budget-usd 0.6 --out data/wm/val
  # training: 10,000 episodes over the four scenarios, then supplements that make every (scenario, driver) cell equal
  $c --episodes 10000 --seed-start 30001 --budget-usd 6.0 --out data/wm/train
  $c --episodes 3990 --seed-start 40001 --env $MERGE --driver rule --out data/wm/train
  $c --episodes 531  --seed-start 44001 --env KoMA-merge-threelane --driver jev --budget-usd 1.0 --out data/wm/train
  $c --episodes 1463 --seed-start 45001 --env KoMA-merge-onelane --driver jev --budget-usd 2.0 --out data/wm/train
  $c --episodes 1998 --seed-start 47001 --env KoMA-merge-roundabout --driver jev --budget-usd 1.5 --out data/wm/train
}

samples() {
  $PY -m JevAD.wm.build_samples --episodes data/wm/train --out data/wm/samples/train --workers $W
  $PY -m JevAD.wm.build_samples --episodes data/wm/val --out data/wm/samples/val --workers $W
}

train() {
  torchrun --nproc_per_node 2 JevAD/wm/train_wm.py --train data/wm/samples/train --val data/wm/samples/val \
      --out checkpoints/wm_trained
}

case "${1:-}" in
  collect|samples|train) "$1" ;;
  *) sed -n '2,9p' "$0" ;;
esac
