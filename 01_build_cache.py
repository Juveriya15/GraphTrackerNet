"""
Step 01 - convert processed .mha volumes into a fast per-patient cache and
audit the labels (Phase 0, issue 1).

For every frame the cache stores the resized image, the mask, the centroid,
the tumour radius, contrast and border distance, and whether the frame is
empty (no tumour). The audit shows how many frames have no tumour and which
patients have no mask file at all. In the submitted analysis these empty
frames were scored with a target of (0, 0) (57% of BraTS samples, 76% of
TrackRAD samples).

Usage:  python 01_build_cache.py [--datasets TRACKRAD BraTS] [--overwrite]
Output: outputs/cache/<dataset>/..., outputs/results/label_audit_<dataset>.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as C
from gtn.data import build_cache
from gtn.utils import banner

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=None)
ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

names = args.datasets or list(C.load_datasets())
C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
for ds in names:
    banner(f"Building cache: {ds}")
    rows = build_cache(ds, overwrite=args.overwrite)
    if not rows:
        continue
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / f"label_audit_{ds}.csv", index=False)
    tot = df.n_frames_original.sum()
    emp = df.n_empty_original.sum()
    print(f"\n  LABEL AUDIT {ds}")
    print(f"    patients                     : {len(df)}")
    print(f"    patients without a mask file : {(~df.has_mask_file.astype(bool)).sum()}")
    print(f"    frames                       : {tot}")
    print(f"    frames without tumour        : {emp} ({100 * emp / max(tot, 1):.1f}%)")
    print(f"    tumour frames kept           : {df.n_tumour_frames.sum()}")
    no_mask = df[~df.has_mask_file.astype(bool)].pid.tolist()
    if no_mask:
        print(f"    no mask file: {', '.join(no_mask[:20])}{' ...' if len(no_mask) > 20 else ''}")
