# SCOPE-COD

**S**tatistics-**C**onditioned, uncertainty-routed (**O**), **P**resence-aware **E**ncoder–decoder for fully supervised
camouflaged object detection. Foundation-ViT (DINOv3) backbone + three new components. See `REPORT.md`.

| Component | What it is | Flag to disable |
|---|---|---|
| N1 Frequency-conditioned LoRA | per-layer / per-token gates (from Laplacian energy + local std) scale each LoRA branch | `--no_fgate` |
| N2 CSSM (center–surround statistics) | Fisher-style centre-vs-ring mean/variance distance at 3 radii, avg-pool only | `--no_cssm` |
| N3 URR (uncertainty-routed refinement) | MLP refines only top-K lowest-margin pixels at 1/2 res using a detail stream | `--no_urr` |
| Edge head | boundary-band supervision injected back into the decoder | `--no_edge` |
| Presence head | image-level "is there a camouflaged object" logit (trained with optional negatives) | `--no_presence` |
| Gram anchoring | keeps adapted patch-similarity structure close to frozen backbone | `--gram_w 1.0` |

## Setup
```bash
pip install -r requirements.txt
huggingface-cli login        # DINOv3 weights are gated; request access on the model page
python tests/smoke_test.py   # CPU sanity check, no weights needed
```
If you do not have DINOv3 access yet use `--backbone facebook/dinov2-large` (patch size 14: pass `--size` as a multiple of 14,
e.g. 448 / 518 / 644; the pyramid is built on the token grid, tested on random-init configs only) or any HF ViT whose blocks live in
one `ModuleList`. Real pretrained weights have NOT been loaded in this repo's tests (no GPU / gated weights in the build sandbox).

## Data layout (standard SINet-V2 protocol: CAMO-train + COD10K-train = 4040 images)
```
DATA/TrainDataset/{Imgs,GT}         DATA/TrainDataset/NegImgs   (optional negatives)
DATA/TestDataset/{CAMO,COD10K,NC4K,CHAMELEON}/{Imgs,GT}
```

## Run
```bash
# one quick single-GPU sanity run
CUDA_VISIBLE_DEVICES=2 python train.py --data_root DATA --out runs/dbg --epochs 2 --bs 4 --eval_every 1

# full ablation suite, one experiment per GPU (GPUs 2-7)
DATA=/path/DATA bash scripts/launch_ablations.sh
# final model with DDP on GPUs 2-7
DATA=/path/DATA bash scripts/train_full_ddp.sh
# evaluate (flip + multi-scale TTA)
python test.py --ckpt runs/final/ema.pt --data_root DATA --tta
```
