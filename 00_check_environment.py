"""
Step 00 - record the software/hardware environment (reviewer 1.3) and check
that the processed data can be found.

Output: outputs/results/environment.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
from gtn.utils import banner, environment_report, save_json

banner("Environment")
rep = environment_report()
for k, v in rep.items():
    print(f"  {k:<16} {v}")
rep["IMG_SIZE"] = C.IMG_SIZE
rep["DATA_ROOT"] = str(C.DATA_ROOT.resolve())
save_json(rep, C.RESULTS_DIR / "environment.json")

banner("Data")
ok = True
for name, ds in C.load_datasets().items():
    root = Path(ds["root"])
    imgs = sorted(root.glob(ds["pattern"]))
    masks = [p for p in imgs if (root / p.name.replace("_img_proc.mha", "_mask_proc.mha")).exists()]
    print(f"  {name:<10} {len(imgs):4d} image files, {len(masks):4d} with a mask file   ({root})")
    if ds.get("role", "main") == "main" and not imgs:
        ok = False
if not ok:
    print("\n  ERROR: no images found. Set GTN_DATA_ROOT or edit DATA_ROOT in config.py.")
    sys.exit(1)
try:
    import monai, einops  # noqa: F401
except ImportError as e:
    print(f"\n  ERROR: {e}. Run: pip install -r requirements.txt")
    sys.exit(1)
print("\n  OK")
