"""
Step 31 - prepare an external or cross-sequence dataset from NIfTI files
(reviewer 1.4) and register it so that the other scripts can use it.

Writes <out>/<pid>_img_proc.mha and <pid>_mask_proc.mha (slices along the
first array axis, i.e. axial for standard NIfTI) and adds the dataset to
outputs/datasets.json.

Examples
--------
BraTS2020 T1ce of the same patients (cross-sequence test on the BraTS test split):
  python 31_prepare_external.py --name BraTS_T1ce --source BraTS --split-from BraTS \
      --images "Datasets/BraTS2020/MICCAI_BraTS2020_TrainingData/*/*_t1ce.nii*" \
      --masks  "{dir}/{case}_seg.nii*" --out Datasets/external/BraTS_T1ce

UCSF-PDGM (independent cohort, FLAIR, every patient is a test patient):
  python 31_prepare_external.py --name UCSF_PDGM --source BraTS --external \
      --images "Datasets/UCSF-PDGM/*/*_FLAIR.nii.gz" \
      --masks  "{dir}/{case}_tumor_segmentation.nii.gz" --out Datasets/external/UCSF_PDGM

{dir} = folder of the image file, {case} = image file name before the
sequence suffix (text before the last underscore). {case} is also used as the
patient id, so for --split-from it must match the ids of the source dataset.
"""
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import SimpleITK as sitk

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--source", required=True, help="main dataset whose trained models are applied (e.g. BraTS)")
ap.add_argument("--images", required=True)
ap.add_argument("--masks", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--split-from", default=None, help="use this dataset's test patients (same patient ids)")
ap.add_argument("--external", action="store_true", help="every patient is a test patient")
ap.add_argument("--labels", nargs="*", type=int, default=None, help="mask labels counted as tumour (default: all > 0)")
ap.add_argument("--temporal", action="store_true")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(args.images))
print(f"{len(files)} image files")
n = 0
for f in files:
    p = Path(f)
    stem = p.name.split(".nii")[0]
    case = stem.rsplit("_", 1)[0] if "_" in stem else stem
    pid = case
    cand = sorted(glob.glob(args.masks.format(dir=str(p.parent), case=case)))
    if not cand:
        print(f"  no mask for {f}, skipped")
        continue
    img = sitk.ReadImage(f)
    msk = sitk.ReadImage(cand[0])
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    m = sitk.GetArrayFromImage(msk)
    m = np.isin(m, args.labels) if args.labels else (m > 0)
    sp = img.GetSpacing()
    for arr, suffix, dtype in [(a, "img", np.float32), (m.astype(np.uint8), "mask", np.uint8)]:
        o = sitk.GetImageFromArray(arr.astype(dtype))
        o.SetSpacing(sp)
        sitk.WriteImage(o, str(out / f"{pid}_{suffix}_proc.mha"), True)
    n += 1
print(f"{n} patients written to {out}")

entry = {"root": str(out), "pattern": "*_img_proc.mha", "temporal": args.temporal, "source": args.source,
         "label": args.name, "role": "external" if args.external else "cross_sequence"}
if args.split_from:
    entry["split_from"] = args.split_from
C.register_dataset(args.name, entry)
print(f"registered '{args.name}' in {C.DATASETS_JSON}. Next: 01_build_cache.py --datasets {args.name}, "
      f"02_make_splits.py, 32_external_validation.py")
