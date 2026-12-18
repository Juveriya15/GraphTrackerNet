"""
Training, inference and metrics, shared by every experiment so that all models
are trained and evaluated in exactly the same way (reviewer 1.5).

Model selection: the checkpoint with the lowest validation mean Euclidean
error on tumour frames is kept (early stopping with patience C.PATIENCE).
Evaluation: test patients only, tumour frames only (Phase 0, issues 1 and 2).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C
from gtn.baselines import seg_loss
from gtn.data import FrameDataset, load_splits, make_loader
from gtn.registry import build_model
from gtn.utils import get_device, load_json, save_json, seed_everything

# ----------------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------------


def compute_loss(model, out, b, lam: float):
    if model.kind == "seg":
        return seg_loss(out["logits"], b["mask"])
    cent = b["cent"]
    loss = F.mse_loss(out["loc"], cent)
    if lam > 0 and model.supports_forecast:
        nv = b["next_valid"]
        per = ((out["fore"] - b["next_cent"]) ** 2).mean(-1)
        loss = loss + lam * (per * nv).sum() / nv.sum().clamp_min(1.0)
    if model.kind == "graph":
        loss = loss + C.ALPHA_COARSE * F.mse_loss(out["coarse"], cent)
        loss = loss + C.BETA_RADIUS * F.mse_loss(torch.log(out["radius_pred"]), torch.log(b["radius"].clamp_min(1e-3)))
    return loss


def _to(b, device):
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def forward(model, b, anchor_mode="model", mask_nodes=None, teacher=False):
    kw = {}
    if model.kind == "graph":
        if anchor_mode == "oracle":
            kw.update(anchor=b["cent"], radius=b["radius"])
        if teacher:
            kw["teacher"] = (b["cent"], b["radius"], C.TEACHER_FORCING_P)
        if mask_nodes:
            kw["mask_nodes"] = mask_nodes
    return model(b["img"], **kw)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


def train_run(run_dir: Path, model_name: str, train_ds: str, seed: int, overrides: dict | None = None,
              lr: float | None = None, batch_size: int | None = None, epochs: int | None = None,
              lam: float | None = None, augment: str = "basic", train_pids=None, val_pids=None,
              init_from: Path | None = None, overwrite: bool = False) -> Path:
    """Trains one model and writes best.pt, history.csv and run.json into run_dir."""
    run_dir = Path(run_dir)
    if (run_dir / "run.json").exists() and not overwrite and load_json(run_dir / "run.json").get("done"):
        print(f"  [skip] {run_dir} already trained")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    device = get_device()
    ds_info = C.load_datasets()[train_ds]
    temporal = ds_info["temporal"]
    lam = (C.LAMBDA_FORECAST if temporal else 0.0) if lam is None else (lam if temporal else 0.0)
    lr = lr or C.LR
    batch_size = batch_size or C.BATCH_SIZE
    epochs = epochs or C.EPOCHS

    split = load_splits(train_ds, seed)
    train_pids = train_pids if train_pids is not None else split["train"]
    val_pids = val_pids if val_pids is not None else split["val"]
    model = build_model(model_name, overrides).to(device)
    if init_from is not None:
        model.load_state_dict(torch.load(init_from, map_location=device))
    with_mask = model.kind == "seg"
    tr = FrameDataset(train_ds, train_pids, augment=augment, with_mask=with_mask)
    va = FrameDataset(train_ds, val_pids, augment="none", with_mask=with_mask)
    tl = make_loader(tr, shuffle=True, batch_size=batch_size)
    vl = make_loader(va, shuffle=False, batch_size=batch_size)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_epoch, bad = math.inf, -1, 0
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for b in tl:
            b = _to(b, device)
            out = forward(model, b, teacher=True)
            loss = compute_loss(model, out, b, lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        val = predict(model, vl)
        val_mee = float(val["err"].mean()) if len(val) else math.inf
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_mee": val_mee, "lr": opt.param_groups[0]["lr"]})
        flag = ""
        if val_mee < best:
            best, best_epoch, bad = val_mee, ep, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
            flag = " *"
        else:
            bad += 1
        print(f"    ep {ep:03d} train {tot / max(nb, 1):.5f}  val MEE {val_mee:.4f}{flag}", flush=True)
        if bad >= C.PATIENCE:
            break
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    save_json({
        "done": True, "model": model_name, "overrides": overrides or {}, "train_ds": train_ds, "seed": seed,
        "lr": lr, "batch_size": batch_size, "epochs_max": epochs, "epochs_run": len(hist), "best_epoch": best_epoch,
        "best_val_mee": best, "lambda": lam, "augment": augment, "n_train_frames": len(tr), "n_val_frames": len(va),
        "n_train_patients": len(train_pids), "init_from": str(init_from) if init_from else None,
    }, run_dir / "run.json")
    return run_dir


def load_run_model(run_dir: Path):
    info = load_json(Path(run_dir) / "run.json")
    model = build_model(info["model"], info.get("overrides"))
    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    return model.to(get_device()).eval(), info


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------


@torch.no_grad()
def predict(model, loader, anchor_mode="model", mask_nodes=None, keep_embeddings=False) -> pd.DataFrame:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    rows, embs = [], []
    for b in loader:
        b = _to(b, device)
        out = forward(model, b, anchor_mode=anchor_mode, mask_nodes=mask_nodes)
        loc = out["loc"].cpu().numpy()
        gt = b["cent"].cpu().numpy()
        mm = b["mm_scale"].cpu().numpy()
        nxt = b["next_cent"].cpu().numpy()
        nv = b["next_valid"].cpu().numpy()
        fore = out["fore"].cpu().numpy() if out.get("fore") is not None else None
        coarse = out["coarse"].cpu().numpy() if out.get("coarse") is not None else None
        oov = out["out_of_view"].float().mean(1).cpu().numpy() if out.get("out_of_view") is not None else None
        if keep_embeddings and out.get("z") is not None:
            embs.append(out["z"].cpu().numpy())
        for i in range(len(loc)):
            r = {
                "pid": b["pid"][i], "t": b["t"][i],
                "gt_x": gt[i, 0], "gt_y": gt[i, 1], "pred_x": loc[i, 0], "pred_y": loc[i, 1],
                "mm_x": mm[i, 0], "mm_y": mm[i, 1], "radius": float(b["radius"][i]),
                "area_px": b["area"][i], "contrast": b["contrast"][i], "border": b["border"][i],
                "next_valid": nv[i], "next_x": nxt[i, 0], "next_y": nxt[i, 1],
            }
            if fore is not None:
                r["fore_x"], r["fore_y"] = fore[i, 0], fore[i, 1]
            if coarse is not None:
                r["coarse_x"], r["coarse_y"] = coarse[i, 0], coarse[i, 1]
            if oov is not None:
                r["frac_nodes_out_of_view"] = oov[i]
            rows.append(r)
    model.train(was_training)
    df = add_errors(pd.DataFrame(rows))
    if keep_embeddings:
        return df, (np.concatenate(embs) if embs else None)
    return df


def add_errors(df: pd.DataFrame) -> pd.DataFrame:
    if not len(df):
        df["err"] = []
        return df
    dx, dy = df.pred_x - df.gt_x, df.pred_y - df.gt_y
    df["err"] = np.sqrt(dx ** 2 + dy ** 2)                              # normalised Euclidean error
    df["err_mm"] = np.sqrt((dx * df.mm_x) ** 2 + (dy * df.mm_y) ** 2)
    df["abs_x"], df["abs_y"] = dx.abs(), dy.abs()
    df["abs_mm"] = ((dx * df.mm_x).abs() + (dy * df.mm_y).abs()) / 2   # Eq. 9 per sample
    if "fore_x" in df:
        fx, fy = df.fore_x - df.next_x, df.fore_y - df.next_y
        df["fore_err"] = np.where(df.next_valid > 0, np.sqrt(fx ** 2 + fy ** 2), np.nan)
        df["fore_err_mm"] = np.where(df.next_valid > 0, np.sqrt((fx * df.mm_x) ** 2 + (fy * df.mm_y) ** 2), np.nan)
        # "no-motion" reference: predict that the tumour stays where it is now
        sx, sy = df.gt_x - df.next_x, df.gt_y - df.next_y
        df["static_err_mm"] = np.where(df.next_valid > 0, np.sqrt((sx * df.mm_x) ** 2 + (sy * df.mm_y) ** 2), np.nan)
    if "coarse_x" in df:
        cx, cy = df.coarse_x - df.gt_x, df.coarse_y - df.gt_y
        df["coarse_err"] = np.sqrt(cx ** 2 + cy ** 2)
    return df


def metrics(df: pd.DataFrame) -> dict:
    """All metrics of the paper. MAE now follows Eq. 9 (per-coordinate), so it differs from MEE."""
    if not len(df):
        return {}
    m = {
        "n_frames": len(df), "n_patients": df.pid.nunique(),
        "MEE": df.err.mean(), "RMSE": float(np.sqrt((df.err ** 2).mean())),
        "MAE": float(((df.abs_x + df.abs_y) / 2).mean()),
        "median": df.err.median(), "p95": df.err.quantile(0.95),
        "MEE_mm": df.err_mm.mean(), "RMSE_mm": float(np.sqrt((df.err_mm ** 2).mean())),
        "MAE_mm": df.abs_mm.mean(), "median_mm": df.err_mm.median(), "p95_mm": df.err_mm.quantile(0.95),
    }
    if "fore_err" in df and df.fore_err.notna().any():
        m["FORE_MEE_mm"] = float(np.nanmean(df.fore_err_mm))
        m["FORE_MEE"] = float(np.nanmean(df.fore_err))
        m["STATIC_MEE_mm"] = float(np.nanmean(df.static_err_mm))
    if "coarse_err" in df:
        m["COARSE_MEE"] = df.coarse_err.mean()
    if "frac_nodes_out_of_view" in df:
        m["frac_nodes_out_of_view"] = df.frac_nodes_out_of_view.mean()
    return {k: float(v) if not isinstance(v, (int, np.integer)) else int(v) for k, v in m.items()}


def evaluate_run(run_dir: Path, test_ds: str, pids=None, tag: str = "", anchor_mode="model",
                 mask_nodes=None, overwrite=False) -> pd.DataFrame:
    """Predicts on test patients of test_ds and saves pred_<test_ds><tag>.csv.gz in run_dir."""
    out_path = Path(run_dir) / f"pred_{test_ds}{tag}.csv.gz"
    if out_path.exists() and not overwrite:
        return pd.read_csv(out_path)
    model, info = load_run_model(run_dir)
    # under cross-validation the test patients are those of the run's fold
    pids = pids if pids is not None else load_splits(test_ds, info.get("seed"))["test"]
    ds = FrameDataset(test_ds, pids, augment="none")
    df = predict(model, make_loader(ds, shuffle=False), anchor_mode=anchor_mode, mask_nodes=mask_nodes)
    df.to_csv(out_path, index=False)
    return df


# ----------------------------------------------------------------------------
# Run folders and hyper-parameter tuning
# ----------------------------------------------------------------------------


def run_path(exp: str, train_ds: str, tag: str, seed: int) -> Path:
    return C.RUNS_DIR / exp / train_ds / tag / f"seed{seed}"


def tuned_hparams(model_name: str, train_ds: str) -> dict:
    p = C.RESULTS_DIR / "tuning" / train_ds / f"{model_name}.json"
    if p.exists():
        best = load_json(p)["best"]
        return {"lr": best["lr"], "batch_size": best["batch_size"]}
    return {}


def tune(model_name: str, train_ds: str, seed: int = 0) -> dict:
    """Grid search of LR x batch size on the validation set (one seed), for every model."""
    results = []
    for lr in C.TUNE_LRS:
        for bs in C.TUNE_BATCH:
            rd = run_path("tuning", train_ds, f"{model_name}_lr{lr:g}_bs{bs}", seed)
            print(f"  tuning {model_name} on {train_ds}: lr={lr:g} batch={bs}")
            train_run(rd, model_name, train_ds, seed, lr=lr, batch_size=bs)
            info = load_json(rd / "run.json")
            results.append({"lr": lr, "batch_size": bs, "val_mee": info["best_val_mee"]})
    best = min(results, key=lambda r: r["val_mee"])
    save_json({"grid": results, "best": best}, C.RESULTS_DIR / "tuning" / train_ds / f"{model_name}.json")
    return best


def collect(exp: str, pattern: str = "pred_*.csv.gz") -> pd.DataFrame:
    """Concatenates every prediction file of an experiment with run metadata columns."""
    frames = []
    for f in sorted((C.RUNS_DIR / exp).glob(f"*/*/seed*/{pattern}")):
        seed_dir = f.parent
        df = pd.read_csv(f)
        df["exp"] = exp
        df["train_ds"] = seed_dir.parent.parent.name
        df["model"] = seed_dir.parent.name
        df["seed"] = int(seed_dir.name[4:])
        df["test_file"] = f.name.replace("pred_", "").replace(".csv.gz", "")
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
