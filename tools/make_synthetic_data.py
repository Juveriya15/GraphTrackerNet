"""
Creates a tiny synthetic dataset with the same file layout as
Datasets/processed_labelled_dataset, so the whole pipeline can be checked end
to end in a few minutes on a CPU (tools/smoke_test.sh).

These images are NOT MRI and the numbers they produce mean nothing.
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def blob_frame(H, W, cx, cy, r, rng, noise=0.08):
    yy, xx = np.mgrid[0:H, 0:W]
    bg = 0.3 + 0.2 * np.sin(xx / W * 3) * np.cos(yy / H * 2) + rng.normal(0, noise, (H, W))
    organ = ((xx - W * 0.5) / (W * 0.4)) ** 2 + ((yy - H * 0.5) / (H * 0.35)) ** 2 < 1
    img = bg + 0.2 * organ
    if r > 0:
        tum = ((xx - cx) / r) ** 2 + ((yy - cy) / (r * 0.8)) ** 2 < 1
        img = img + 0.35 * tum
        return img.astype(np.float32), tum.astype(np.uint8)
    return img.astype(np.float32), np.zeros((H, W), np.uint8)


def write(arr, path, spacing):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(spacing)
    sitk.WriteImage(im, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-trackrad", type=int, default=10)
    ap.add_argument("--n-brats", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(1, a.n_trackrad + 1):
        H, W, T = 96, 112, 24
        cx0, cy0, r = rng.uniform(35, 75), rng.uniform(35, 60), rng.uniform(6, 12)
        imgs, masks = [], []
        for t in range(T):
            cy = cy0 + 8 * np.sin(2 * np.pi * t / 8)
            cx = cx0 + 2 * np.cos(2 * np.pi * t / 8)
            im, m = blob_frame(H, W, cx, cy, r if (i % 4 != 0 or t > 3) else 0, rng)
            imgs.append(im)
            masks.append(m)
        pid = f"A_{i:03d}"
        write(np.stack(imgs) * 1000, out / f"{pid}_img_proc.mha", (1.5, 1.5, 1.0))
        if i != a.n_trackrad:   # last patient: no mask file (like unlabelled cases)
            write(np.stack(masks), out / f"{pid}_mask_proc.mha", (1.5, 1.5, 1.0))
    for i in range(1, a.n_brats + 1):
        H = W = 80
        S = 20
        cx, cy, rmax = rng.uniform(25, 55), rng.uniform(25, 55), rng.uniform(6, 12)
        imgs, masks = [], []
        for s in range(S):
            rr = rmax * max(0.0, 1 - abs(s - 10) / 6)
            im, m = blob_frame(H, W, cx + 0.3 * (s - 10), cy, rr, rng)
            imgs.append(im)
            masks.append(m)
        pid = f"BraTS20_Training_{i:03d}"
        write(np.stack(imgs) * 500, out / f"{pid}_img_proc.mha", (1.0, 1.0, 1.0))
        write(np.stack(masks), out / f"{pid}_mask_proc.mha", (1.0, 1.0, 1.0))
    print(f"synthetic data written to {out}")


if __name__ == "__main__":
    main()
