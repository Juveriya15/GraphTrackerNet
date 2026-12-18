"""
Step 02 - patient-level train / validation / test splits, one per dataset
(Phase 0, issues 2 and 6). Saved to outputs/splits/<dataset>.json and used by
every later script, so all models see exactly the same test patients.

Split: 70 / 10 / 20 % of patients with at least C.MIN_VALID_FRAMES tumour
frames, seed C.SPLIT_SEED. Also stores the few-shot patients used in the
cross-domain fine-tuning experiment.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
from gtn.data import make_splits
from gtn.utils import banner

banner("Patient-level splits")
for ds in C.load_datasets():
    if not (C.CACHE_DIR / ds / "index.csv").exists():
        print(f"  {ds}: no cache, skipped")
        continue
    s = make_splits(ds)
    if "folds" in s:
        print(f"  {ds:<10} {s['cv_folds']}-fold patient-level cross-validation, {len(s['all_patients'])} patients "
              f"| excluded {len(s['excluded_too_few_tumour_frames'])}")
        for k, f in enumerate(s["folds"]):
            print(f"      fold {k}: train {len(f['train'])} | val {len(f['val'])} | test {len(f['test'])} {f['test']}")
        continue
    print(f"  {ds:<10} train {len(s['train']):4d} | val {len(s['val']):4d} | test {len(s['test']):4d} "
          f"| excluded {len(s['excluded_too_few_tumour_frames']):3d} | few-shot {len(s['few_shot'])}")
