"""
Rebuilds Datasets/processed_labelled_dataset (<pid>_img_proc.mha and
<pid>_mask_proc.mha) from freshly downloaded public data, for example after
the processed folder was deleted.

Only a format conversion is done here: one image stack and one binary tumour
mask per patient, with frames or slices along the first array axis and the
pixel spacing kept. All intensity normalisation, resizing and the removal of
empty frames are done later by 01_build_cache.py, so the result does not
depend on how the old processed files were made.

BraTS2020 (FLAIR + seg, whole tumour = every label > 0):
  python tools/rebuild_dataset.py \
      --images "Datasets/raw/BraTS2020/MICCAI_BraTS2020_TrainingData/*/*_flair.nii*" \
      --masks  "{dir}/{case}_seg.nii*"

TrackRAD2025 labelled set (one folder per patient; frames are on the LAST
array axis of the raw files, hence --time-axis 2):
  python tools/rebuild_dataset.py --pid-from folder --time-axis 2 \
      --images "Datasets/raw/trackrad2025_labeled/*/images/*.mha" \
      --masks  "Datasets/raw/trackrad2025_labeled/{pid}/targets/*.mha"

Placeholders in --masks:
  {dir}  folder of the image file
  {case} image file name without extension and without the text after the last "_"
  {pid}  patient id (see --pid-from)
Use --dry-run first to check which image is matched with which mask.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def strip_ext(name: str) -> str:
    for ext in (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--images", required=True, help="glob pattern of the image files (quote it)")
ap.add_argument("--masks", required=True, help="pattern of the matching mask file, with {dir}/{case}/{pid}")
ap.add_argument("--out", default="Datasets/processed_labelled_dataset")
ap.add_argument("--pid-from", choices=["case", "folder", "parent"], default="case",
                help="patient id: image-file case name (BraTS), the image's folder, or the folder above it (TrackRAD)")
ap.add_argument("--labels", nargs="*", type=int, default=None, help="mask labels counted as tumour (default: all > 0)")
ap.add_argument("--time-axis", type=int, default=0,
                help="array axis that holds the frames/slices (TrackRAD2025 raw files: 2); moved to the front")
ap.add_argument("--overwrite", action="store_true")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

files = sorted(glob.glob(args.images))
print(f"{len(files)} image files match {args.images}")
out = Path(args.out)
if not args.dry_run:
    out.mkdir(parents=True, exist_ok=True)

n_ok = n_skip = 0
for f in files:
    p = Path(f)
    stem = strip_ext(p.name)
    case = stem.rsplit("_", 1)[0] if "_" in stem else stem
    if args.pid_from == "case":
        pid = case
    elif args.pid_from == "folder":
        pid = p.parent.name if p.parent.name not in ("images", "image", "frames") else p.parent.parent.name
    else:
        pid = p.parent.parent.name
    cand = sorted(glob.glob(args.masks.format(dir=str(p.parent), case=case, pid=pid)))
    if not cand:
        print(f"  {pid}: no mask found, skipped")
        n_skip += 1
        continue
    if args.dry_run:
        print(f"  {pid}: {f}  +  {cand[0]}")
        n_ok += 1
        continue
    if (out / f"{pid}_img_proc.mha").exists() and not args.overwrite:
        n_ok += 1
        continue

    img = sitk.ReadImage(f)
    msk = sitk.ReadImage(cand[0])
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    m = sitk.GetArrayFromImage(msk)
    if a.ndim == 2:
        a, m = a[None], m[None]
    if a.ndim == 4:                      # e.g. a trailing channel axis of size 1
        a, m = a[..., 0], (m[..., 0] if m.ndim == 4 else m)
    if a.shape != m.shape:
        print(f"  {pid}: image {a.shape} and mask {m.shape} differ, skipped")
        n_skip += 1
        continue
    m = (np.isin(m, args.labels) if args.labels else (m > 0)).astype(np.uint8)
    sp_arr = list(img.GetSpacing())[::-1][: a.ndim]       # spacing per array axis
    ax = args.time_axis % a.ndim
    if ax != 0:                                           # put the frame axis first
        a, m = np.moveaxis(a, ax, 0), np.moveaxis(m, ax, 0)
        sp_arr = [sp_arr[ax]] + [s for i, s in enumerate(sp_arr) if i != ax]
    a, m = np.ascontiguousarray(a), np.ascontiguousarray(m)
    sp = tuple(float(s) for s in sp_arr[::-1])            # back to ITK order (x, y, frame)
    for arr, suffix in [(a, "img"), (m, "mask")]:
        o = sitk.GetImageFromArray(arr)
        o.SetSpacing(sp)
        sitk.WriteImage(o, str(out / f"{pid}_{suffix}_proc.mha"), True)
    print(f"  {pid}: {a.shape[0]} frames, {int((m.reshape(len(m), -1).sum(1) > 0).sum())} with tumour")
    n_ok += 1

print(f"done: {n_ok} patients {'matched' if args.dry_run else 'written to ' + str(out)}, {n_skip} skipped")
