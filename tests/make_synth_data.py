"""Create a tiny synthetic COD-style dataset (textured background + same-texture blob) for pipeline tests."""
import os, sys
import cv2
import numpy as np

root = sys.argv[1]
rng = np.random.default_rng(0)


def sample(n=96):
    bg = (rng.random((n, n, 3)) * 80 + 90).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), 2)
    m = np.zeros((n, n), np.uint8)
    cv2.ellipse(m, (int(rng.integers(30, 66)), int(rng.integers(30, 66))), (int(rng.integers(10, 22)), int(rng.integers(8, 18))),
                int(rng.integers(0, 180)), 0, 360, 255, -1)
    fg = bg + rng.normal(0, 9, bg.shape).astype(np.float32)  # same mean, different high-freq statistics
    img = np.where(m[..., None] > 0, fg, bg).clip(0, 255).astype(np.uint8)
    return img, m


def dump(d, n, neg=0):
    os.makedirs(f"{d}/Imgs", exist_ok=True); os.makedirs(f"{d}/GT", exist_ok=True)
    for i in range(n):
        img, m = sample()
        cv2.imwrite(f"{d}/Imgs/{i:03d}.jpg", img); cv2.imwrite(f"{d}/GT/{i:03d}.png", m)
    if neg:
        os.makedirs(f"{d}/NegImgs", exist_ok=True)
        for i in range(neg):
            cv2.imwrite(f"{d}/NegImgs/n{i:03d}.jpg", sample()[0] * 0 + (rng.random((96, 96, 3)) * 255).astype(np.uint8))


dump(f"{root}/TrainDataset", 16, neg=4)
dump(f"{root}/TestDataset/COD10K", 6)
