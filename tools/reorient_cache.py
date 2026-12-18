"""
Turns the cached frames of one dataset so that the head points the same way as
in a reference dataset (for example UCSF-PDGM to match BraTS). Works directly
on outputs/cache/<dataset>/, so the original scans are not needed.

Run from the repository folder:
    python tools/reorient_cache.py --dataset UCSF_PDGM --reference BraTS
It tries all 8 rotations/flips, prints how well each one matches the reference
(average head outline), applies the best one to img.npy, mask.npy and meta.npz
of every patient, and records it so it is never applied twice.
Use --dry-run to only print the scores, or --k/--flip to force a choice.
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import config as C


def transform(a, k, flip):
    """a: (..., H, W). Rotates by k*90 degrees (np.rot90), then flips left-right."""
    a = np.rot90(a, k, axes=(-2, -1))
    return a[..., ::-1] if flip else a


def transform_xy(cent, k, flip):
    """Normalised (x, y) centroids under the same transform."""
    x, y = cent[..., 0].copy(), cent[..., 1].copy()
    for _ in range(k % 4):               # np.rot90 once: x' = y, y' = 1 - x
        x, y = y, 1 - x
    if flip:
        x = 1 - x
    return np.stack([x, y], -1).astype(cent.dtype)


def silhouette(ds, max_patients=40, size=64):
    acc, n = np.zeros((size, size)), 0
    for p in sorted(glob.glob(str(C.CACHE_DIR / ds / "*" / "img.npy")))[:max_patients]:
        img = np.load(p, mmap_mode="r")
        idx = np.linspace(0, len(img) - 1, min(10, len(img))).astype(int)
        fr = np.asarray(img[idx], np.float32) > 0.05
        s = fr.shape[-1] // size
        acc += fr[:, : s * size, : s * size].reshape(len(idx), size, s, size, s).mean((0, 2, 4))
        n += 1
    return acc / max(n, 1)


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--reference", required=True)
ap.add_argument("--k", type=int, default=None, help="force: number of 90-degree turns (0-3)")
ap.add_argument("--flip", type=int, default=None, help="force: 1 = flip left-right after turning")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

root = C.CACHE_DIR / args.dataset
pdirs = sorted(p.parent for p in root.glob("*/meta.npz"))
if not pdirs:
    sys.exit(f"no cache in {root}")
if "orient_k" in np.load(pdirs[0] / "meta.npz"):
    sys.exit(f"{args.dataset} cache was already reoriented; nothing done")

ref, tgt = silhouette(args.reference), silhouette(args.dataset)
scores = {}
for k in range(4):
    for flip in (0, 1):
        t = transform(tgt, k, flip)
        scores[(k, flip)] = float(np.corrcoef(ref.ravel(), t.ravel())[0, 1])
        print(f"  turn {90 * k:3d} deg, flip {flip}: match {scores[(k, flip)]:.3f}")
k, flip = max(scores, key=scores.get)
if args.k is not None:
    k, flip = args.k % 4, int(args.flip or 0)
print(f"chosen: turn {90 * k} deg, flip {flip}")
if args.dry_run or (k == 0 and not flip):
    sys.exit(0)

for pdir in pdirs:
    for name in ("img.npy", "mask.npy"):
        a = np.load(pdir / name)
        np.save(pdir / name, np.ascontiguousarray(transform(a, k, flip)))
    m = dict(np.load(pdir / "meta.npz"))
    m["cent"] = transform_xy(m["cent"], k, flip)
    if k % 2:                                       # height and width swap
        m["H"], m["W"] = m["W"], m["H"]
        m["spacing"] = m["spacing"][::-1].copy()
    m["orient_k"], m["orient_flip"] = k, flip
    np.savez(pdir / "meta.npz", **m)

idx = root / "index.csv"
if idx.exists() and k % 2:
    with open(idx) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["H"], r["W"] = r["W"], r["H"]
        r["spacing_x_mm"], r["spacing_y_mm"] = r["spacing_y_mm"], r["spacing_x_mm"]
    with open(idx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
print(f"done: {len(pdirs)} patients of {args.dataset} reoriented")
