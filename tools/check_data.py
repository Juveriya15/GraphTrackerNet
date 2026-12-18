"""
Data sanity check. Run from your home folder:
    python tools/check_data.py
Prints the array layout of one TrackRAD patient (to find which axis is time)
and saves outputs/figures/check_data.png with image + mask overlays of what
the models actually see for TrackRAD, BraTS and UCSF-PDGM.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

print("DATA_ROOT:", C.DATA_ROOT)
for pid in ["A_001", "A_003"]:
    f = C.DATA_ROOT / f"{pid}_img_proc.mha"
    if not f.exists():
        continue
    img = sitk.ReadImage(str(f))
    msk = sitk.ReadImage(str(C.DATA_ROOT / f"{pid}_mask_proc.mha"))
    a, m = sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(msk)
    print(f"\n{pid}: image array shape {a.shape}, mask shape {m.shape}, spacing {img.GetSpacing()}")
    for ax in range(m.ndim):
        other = tuple(j for j in range(m.ndim) if j != ax)
        frac = (m.sum(axis=other) > 0).mean()
        print(f"  axis {ax} (length {m.shape[ax]}): {100 * frac:.1f}% of slices along this axis contain tumour")
    meta = C.DATA_ROOT / f"{pid}_metadata_proc.json"
    if meta.exists():
        print("  metadata:", json.dumps(json.loads(meta.read_text()))[:600])

fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for r, ds in enumerate(["TRACKRAD", "BraTS", "UCSF_PDGM"]):
    pdirs = sorted(glob.glob(str(C.CACHE_DIR / ds / "*" / "img.npy")))
    for c in range(4):
        axes[r, c].axis("off")
    if not pdirs:
        continue
    pdir = Path(pdirs[0]).parent
    img = np.load(pdir / "img.npy").astype(np.float32)
    msk = np.load(pdir / "mask.npy")
    has = np.nonzero(msk.reshape(len(msk), -1).sum(1) > 0)[0]
    pick = has[np.linspace(0, len(has) - 1, 4).astype(int)] if len(has) else np.arange(min(4, len(img)))
    for c, t in enumerate(pick):
        axes[r, c].imshow(img[t], cmap="gray")
        if msk[t].any():
            axes[r, c].contour(msk[t], levels=[0.5], colors="r", linewidths=0.8)
        axes[r, c].set_title(f"{ds} {pdir.name} frame {t}", fontsize=8)
out = C.FIG_DIR / "check_data.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("\nsaved", out)
