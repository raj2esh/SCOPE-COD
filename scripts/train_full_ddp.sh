#!/usr/bin/env bash
# Final model: DDP over GPUs 2-7 (effective batch = 6 x BS). Bigger input + longer schedule than the ablations.
#   usage: DATA=/path/to/COD_data bash scripts/train_full_ddp.sh
set -euo pipefail
DATA=${DATA:?set DATA}
GPUS=${GPUS:-2,3,4,5,6,7}
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=$N train.py \
  --data_root "$DATA" --out "${OUT:-runs/final}" \
  --backbone "${BACKBONE:-facebook/dinov3-vitl16-pretrain-lvd1689m}" \
  --size "${SIZE:-640}" --epochs "${EPOCHS:-100}" --bs "${BS:-4}" --gram_w 1.0 --eval_every 10
