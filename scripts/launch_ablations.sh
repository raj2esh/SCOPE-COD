#!/usr/bin/env bash
# Run the ablation suite, ONE experiment per GPU, in parallel.
# GPUs 0 and 1 are skipped by default because they are busy (GPU 0: 90% util, 35 GiB in your nvidia-smi snapshot).
#   usage: DATA=/path/to/COD_data GPUS="2 3 4 5 6 7" bash scripts/launch_ablations.sh
set -euo pipefail
DATA=${DATA:?set DATA to the dataset root}
GPUS=${GPUS:-"2 3 4 5 6 7"}
BACKBONE=${BACKBONE:-facebook/dinov3-vitl16-pretrain-lvd1689m}   # fallback: facebook/dinov2-large
SIZE=${SIZE:-512}   # dinov2-large uses patch 14 -> must be a multiple of 14 (e.g. 518)
EPOCHS=${EPOCHS:-60}
BS=${BS:-8}
OUT=${OUT:-runs}

# name | extra flags     (A0 = frozen backbone baseline, then add components one at a time, then leave-one-out)
EXPS=(
  "A0_frozen_fpn      |--lora_r 0 --no_fgate --no_cssm --no_urr --no_edge --no_presence"
  "A1_lora            |--no_fgate --no_cssm --no_urr --no_edge --no_presence"
  "A2_lora_fgate      |--no_cssm --no_urr --no_edge --no_presence"
  "A3_plus_cssm       |--no_urr --no_edge --no_presence"
  "A4_plus_urr        |--no_edge --no_presence"
  "A5_plus_edge       |--no_presence"
  "FULL               |"
  "FULL_gram          |--gram_w 1.0"
  "FULL_negatives     |--use_negatives"
  "L1_minus_fgate     |--no_fgate"
  "L2_minus_cssm      |--no_cssm"
  "L3_minus_urr       |--no_urr"
  "R8_rank8           |--lora_r 8"
  "R32_rank32         |--lora_r 32"
  "FT_last4           |--unfreeze_last_n 4"
)
set -- $GPUS; NG=$#; GP=($GPUS)
i=0
for e in "${EXPS[@]}"; do
  name=$(echo "${e%%|*}" | xargs); flags=${e#*|}
  gpu=${GP[$((i % NG))]}
  # wait for a free slot once all GPUs have a job
  if [ $i -ge $NG ] && [ $((i % NG)) -eq 0 ]; then wait; fi
  mkdir -p "$OUT/$name"
  echo "[launch] $name on GPU $gpu :: $flags"
  CUDA_VISIBLE_DEVICES=$gpu nohup python train.py --data_root "$DATA" --out "$OUT/$name" \
      --backbone "$BACKBONE" --size "$SIZE" --epochs "$EPOCHS" --bs "$BS" $flags > "$OUT/$name/log.txt" 2>&1 &
  i=$((i+1))
done
wait
echo "all done; summary:"; python scripts/summarize.py "$OUT"
