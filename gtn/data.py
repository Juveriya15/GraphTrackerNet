"""
Data pipeline: processed .mha files -> per-patient cache -> patient-level splits
-> PyTorch datasets of tumour-containing frames.

Fixes relative to the submitted version
  * Frames whose mask is empty (target (0, 0) before) are flagged and never
    used as localisation targets (Phase 0, issue 1).
  * Splits are made per dataset, at patient level, and saved to disk so every
    script uses the same test patients (issues 2 and 6).
  * Pixel spacing is kept so errors can be reported in millimetres (R1.3, R1.8).
  * Per-frame tumour size, border distance and contrast are stored for the
    stratified analysis (R1.11).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import config as C
from gtn.utils import load_json, save_json

# ----------------------------------------------------------------------------
# Reading processed volumes
# ----------------------------------------------------------------------------


def patient_ids(ds_name: str) -> list[str]:
    ds = C.load_datasets()[ds_name]
    root = Path(ds["root"])
    suffix = "_img_proc.mha"
    return sorted(p.name[: -len(suffix)] for p in root.glob(ds["pattern"]))


def read_patient(ds_name: str, pid: str):
    """Returns image (T,H,W) float32, mask (T,H,W) uint8 or None, spacing (sx, sy) in mm."""
    import SimpleITK as sitk

    root = Path(C.load_datasets()[ds_name]["root"])
    img_itk = sitk.ReadImage(str(root / f"{pid}_img_proc.mha"))
    img = sitk.GetArrayFromImage(img_itk).astype(np.float32)
    if img.ndim == 2:
        img = img[None]
    spacing = tuple(float(s) for s in img_itk.GetSpacing()[:2])  # (x, y)
    mask_path = root / f"{pid}_mask_proc.mha"
    mask = None
    if mask_path.exists():
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))
        if mask.ndim == 2:
            mask = mask[None]
        mask = (mask > 0).astype(np.uint8)
        if mask.shape != img.shape:
            raise ValueError(f"{pid}: mask shape {mask.shape} != image shape {img.shape}")
    return img, mask, spacing


# ----------------------------------------------------------------------------
# Cache building
# ----------------------------------------------------------------------------


def _resize_stack(stack: np.ndarray, size: int, mode: str) -> np.ndarray:
    out = []
    for i in range(0, len(stack), 64):
        t = torch.from_numpy(np.ascontiguousarray(stack[i : i + 64])).float()[:, None]
        if mode == "bilinear":
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        else:
            t = F.interpolate(t, size=(size, size), mode="nearest")
        out.append(t[:, 0].numpy())
    return np.concatenate(out, 0)


def _frame_stats(img: np.ndarray, mask: np.ndarray):
    """Centroid (normalised x, y), area (px), contrast, border distance for one frame."""
    from scipy import ndimage

    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    area = len(xs)
    if area < C.MIN_TUMOUR_PIXELS:
        return None
    cx = (xs.mean() + 0.5) / W
    cy = (ys.mean() + 0.5) / H
    r_px = math.sqrt(area / math.pi)
    ring = ndimage.binary_dilation(mask > 0, iterations=max(2, int(round(r_px)))) & (mask == 0)
    inside = img[mask > 0].mean()
    outside = img[ring].mean() if ring.any() else img.mean()
    contrast = (inside - outside) / (img.std() + 1e-6)
    border = min(cx, 1 - cx, cy, 1 - cy)
    return cx, cy, area, contrast, border


def build_cache(ds_name: str, overwrite: bool = False) -> list[dict]:
    """Writes cache/<ds>/<pid>/{img.npy, mask.npy, meta.npz} and cache/<ds>/index.csv."""
    ds = C.load_datasets()[ds_name]
    out_root = C.CACHE_DIR / ds_name
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    pids = patient_ids(ds_name)
    if not pids:
        print(f"  [{ds_name}] no files matching {ds['pattern']} in {ds['root']}")
    for pid in pids:
        pdir = out_root / pid
        if (pdir / "meta.npz").exists() and not overwrite:
            meta = np.load(pdir / "meta.npz")
            rows.append(_index_row(pid, meta))
            continue
        img, mask, spacing = read_patient(ds_name, pid)
        T, H, W = img.shape
        has_mask = mask is not None
        if mask is None:
            mask = np.zeros_like(img, dtype=np.uint8)

        lo, hi = np.percentile(img, C.INTENSITY_PERCENTILES)
        img_n = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)

        cent = np.zeros((T, 2), np.float32)
        area = np.zeros(T, np.float32)
        contrast = np.zeros(T, np.float32)
        border = np.zeros(T, np.float32)
        empty = np.ones(T, bool)
        for t in range(T):
            st = _frame_stats(img_n[t], mask[t])
            if st is not None:
                cent[t] = st[:2]
                area[t], contrast[t], border[t] = st[2:]
                empty[t] = False

        keep = np.arange(T)
        if not ds["temporal"] and not C.KEEP_EMPTY_FRAMES_STATIC:
            keep = np.nonzero(~empty)[0]
        if len(keep) == 0:
            keep = np.arange(min(T, 1))

        img_r = _resize_stack(img_n[keep], C.IMG_SIZE, "bilinear").astype(np.float16)
        mask_r = _resize_stack(mask[keep].astype(np.float32), C.IMG_SIZE, "nearest").astype(np.uint8)
        radius = np.sqrt(area / math.pi) / math.sqrt(H * W)   # normalised radius

        pdir.mkdir(parents=True, exist_ok=True)
        np.save(pdir / "img.npy", img_r)
        np.save(pdir / "mask.npy", mask_r)
        np.savez(
            pdir / "meta.npz",
            cent=cent[keep], area=area[keep], radius=radius[keep].astype(np.float32),
            contrast=contrast[keep], border=border[keep], empty=empty[keep],
            frame_idx=keep, H=H, W=W, spacing=np.array(spacing, np.float32),
            n_frames_original=T, n_empty_original=int(empty.sum()), has_mask=has_mask,
        )
        meta = np.load(pdir / "meta.npz")
        rows.append(_index_row(pid, meta))
        print(f"  [{ds_name}] {pid}: {T} frames, {int((~empty).sum())} with tumour, mask file: {has_mask}")

    if rows:
        with open(out_root / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def _index_row(pid, meta) -> dict:
    return {
        "pid": pid,
        "n_frames_original": int(meta["n_frames_original"]),
        "n_empty_original": int(meta["n_empty_original"]),
        "n_tumour_frames": int((~meta["empty"]).sum()),
        "pct_empty": round(100 * int(meta["n_empty_original"]) / max(1, int(meta["n_frames_original"])), 1),
        "has_mask_file": bool(meta["has_mask"]),
        "H": int(meta["H"]), "W": int(meta["W"]),
        "spacing_x_mm": float(meta["spacing"][0]), "spacing_y_mm": float(meta["spacing"][1]),
    }


def read_index(ds_name: str) -> list[dict]:
    path = C.CACHE_DIR / ds_name / "index.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run 01_build_cache.py first")
    with open(path) as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------


def make_splits(ds_name: str) -> dict:
    ds = C.load_datasets()[ds_name]
    idx = read_index(ds_name)
    valid = [r["pid"] for r in idx if int(r["n_tumour_frames"]) >= C.MIN_VALID_FRAMES]
    excluded = [r["pid"] for r in idx if int(r["n_tumour_frames"]) < C.MIN_VALID_FRAMES]

    if ds.get("role") == "external":
        split = {"train": [], "val": [], "test": valid}
    elif ds.get("split_from"):
        parent = load_splits(ds["split_from"])
        split = {k: [p for p in parent[k] if p in valid] for k in ("train", "val", "test")}
    elif C.is_cv(ds_name):
        return _make_cv_splits(ds_name, valid, excluded)
    else:
        rng = np.random.default_rng(C.SPLIT_SEED)
        order = list(valid)
        rng.shuffle(order)
        n = len(order)
        n_test = max(1, int(round(n * C.SPLIT_FRACTIONS[2])))
        n_val = max(1, int(round(n * C.SPLIT_FRACTIONS[1])))
        split = {
            "test": sorted(order[:n_test]),
            "val": sorted(order[n_test : n_test + n_val]),
            "train": sorted(order[n_test + n_val :]),
        }
    split["excluded_too_few_tumour_frames"] = excluded
    rng = np.random.default_rng(C.SPLIT_SEED + 1)
    tr = list(split["train"])
    rng.shuffle(tr)
    split["few_shot"] = sorted(tr[: C.FEW_SHOT_PATIENTS])
    if C.QUICK:  # keep the smoke test tiny
        split = {k: v[:4] if k != "excluded_too_few_tumour_frames" else v for k, v in split.items()}
    save_json(split, C.SPLITS_DIR / f"{ds_name}.json")
    return split


def _make_cv_splits(ds_name: str, valid: list, excluded: list) -> dict:
    """Patient-level K-fold cross-validation. Fold k: test = k-th group of patients,
    val = C.CV_VAL_PATIENTS of the remaining patients, train = the rest."""
    k_folds = min(C.CV_FOLDS[ds_name], len(valid))
    rng = np.random.default_rng(C.SPLIT_SEED)
    order = list(valid)
    rng.shuffle(order)
    groups = [sorted(order[i::k_folds]) for i in range(k_folds)]
    folds = []
    for k in range(k_folds):
        rest = [p for p in order if p not in groups[k]]
        r = np.random.default_rng(C.SPLIT_SEED + 100 + k)
        rest = list(r.permutation(rest))
        n_val = min(C.CV_VAL_PATIENTS, max(1, len(rest) - 1))
        f = {"test": groups[k], "val": sorted(rest[:n_val]), "train": sorted(rest[n_val:])}
        f["few_shot"] = sorted(list(r.permutation(f["train"]))[: C.FEW_SHOT_PATIENTS])
        folds.append(f)
    split = dict(folds[0])
    split.update({"cv_folds": k_folds, "folds": folds, "excluded_too_few_tumour_frames": excluded,
                  "all_patients": sorted(valid)})
    save_json(split, C.SPLITS_DIR / f"{ds_name}.json")
    return split


def load_splits(ds_name: str, seed: int | None = None) -> dict:
    """The split of a dataset. For a cross-validated dataset, `seed` selects the
    fold (seed % K) that a training run with that seed uses."""
    path = C.SPLITS_DIR / f"{ds_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run 02_make_splits.py first")
    s = load_json(path)
    if "folds" in s and seed is not None:
        f = dict(s["folds"][seed % s["cv_folds"]])
        f["excluded_too_few_tumour_frames"] = s["excluded_too_few_tumour_frames"]
        f["fold"] = seed % s["cv_folds"]
        return f
    return s


def all_test_pids(ds_name: str) -> list:
    """Every patient that is a test patient in some run (all patients under CV)."""
    s = load_splits(ds_name)
    return s.get("all_patients", s["test"])


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------


class FrameDataset(Dataset):
    """
    One item = one tumour-containing frame of one patient.

    Returns a dict with
      img        (1, S, S) float32 in [0, 1]
      cent       (2,) ground-truth centroid, normalised (x, y)
      radius     ()  ground-truth normalised radius sqrt(area/pi)/sqrt(H*W)
      next_cent  (2,) centroid of the next frame (temporal datasets)
      next_valid ()  1 if next_cent is a real target, else 0
      mm_scale   (2,) millimetres per normalised unit in x and y
      mask       (1, S, S) only if with_mask=True (segmentation baseline)
    """

    def __init__(self, ds_name: str, pids: list[str], augment: str = "none",
                 with_mask: bool = False, temporal: bool | None = None):
        self.ds_name = ds_name
        self.pids = list(pids)
        self.augment = augment
        self.with_mask = with_mask
        self.temporal = C.load_datasets()[ds_name]["temporal"] if temporal is None else temporal
        self.meta = {}
        self.items = []
        for pid in self.pids:
            m = dict(np.load(C.CACHE_DIR / ds_name / pid / "meta.npz"))
            self.meta[pid] = m
            for t in np.nonzero(~m["empty"])[0]:
                self.items.append((pid, int(t)))
        self._img = {}
        self._mask = {}

    def __len__(self):
        return len(self.items)

    def _arr(self, pid, kind):
        store = self._img if kind == "img" else self._mask
        if pid not in store:
            store[pid] = np.load(C.CACHE_DIR / self.ds_name / pid / f"{kind}.npy", mmap_mode="r")
        return store[pid]

    def __getitem__(self, i):
        pid, t = self.items[i]
        m = self.meta[pid]
        img = np.asarray(self._arr(pid, "img")[t], dtype=np.float32)
        cent = m["cent"][t].astype(np.float32).copy()
        T = len(m["empty"])
        consecutive = t + 1 < T and m["frame_idx"][t + 1] == m["frame_idx"][t] + 1
        next_valid = bool(self.temporal and consecutive and not m["empty"][t + 1])
        next_cent = m["cent"][t + 1].astype(np.float32).copy() if next_valid else cent.copy()
        mask = np.asarray(self._arr(pid, "mask")[t], dtype=np.float32) if self.with_mask else None

        if self.augment != "none":
            img, cent, next_cent, mask = augment_frame(img, cent, next_cent, mask, self.augment)

        H, W = int(m["H"]), int(m["W"])
        sx, sy = [float(s) for s in m["spacing"]]
        out = {
            "img": torch.from_numpy(np.ascontiguousarray(img))[None],
            "cent": torch.from_numpy(cent),
            "radius": torch.tensor(float(m["radius"][t])),
            "next_cent": torch.from_numpy(next_cent),
            "next_valid": torch.tensor(float(next_valid)),
            "mm_scale": torch.tensor([sx * W, sy * H], dtype=torch.float32),
            "pid": pid,
            "t": int(m["frame_idx"][t]),
            "area": float(m["area"][t]),
            "contrast": float(m["contrast"][t]),
            "border": float(m["border"][t]),
        }
        if mask is not None:
            out["mask"] = torch.from_numpy(np.ascontiguousarray(mask))[None]
        return out


def augment_frame(img, cent, next_cent, mask, level: str):
    """'basic': random horizontal flip + mild gamma.
    'strong': adds contrast, bias field and noise (cross-domain robustness, R1.7)."""
    rng = np.random
    if rng.rand() < 0.5:
        img = img[:, ::-1]
        cent = np.array([1 - cent[0], cent[1]], np.float32)
        next_cent = np.array([1 - next_cent[0], next_cent[1]], np.float32)
        if mask is not None:
            mask = mask[:, ::-1]
    g = rng.uniform(0.8, 1.25) if level == "basic" else rng.uniform(0.6, 1.6)
    img = np.clip(img, 0, 1) ** g
    if level == "strong":
        S = img.shape[0]
        yy, xx = np.mgrid[0:S, 0:S] / S
        coeffs = rng.normal(0, 0.3, 4)
        bias = np.exp(coeffs[0] * (xx - 0.5) + coeffs[1] * (yy - 0.5) + coeffs[2] * (xx - 0.5) * (yy - 0.5))
        img = img * bias
        img = (img - img.mean()) * rng.uniform(0.7, 1.4) + img.mean()
        img = img + rng.normal(0, rng.uniform(0, 0.05), img.shape)
        img = np.clip(img, 0, 1)
    return img.astype(np.float32), cent, next_cent, mask


def collate(batch: list[dict]) -> dict:
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if isinstance(v[0], torch.Tensor) else v
    return out


def make_loader(ds: FrameDataset, shuffle: bool, batch_size: int | None = None):
    from torch.utils.data import DataLoader

    return DataLoader(
        ds, batch_size=batch_size or C.BATCH_SIZE, shuffle=shuffle, collate_fn=collate,
        num_workers=C.NUM_WORKERS, pin_memory=torch.cuda.is_available(),
        persistent_workers=C.NUM_WORKERS > 0, drop_last=False,
    )
