"""Builds any model of the study from its name plus optional overrides."""

from __future__ import annotations

from gtn.baselines import CNNRegressor, NNUNetSeg, ResNet18Regressor, SwinUNETRRegressor
from gtn.model import VARIANTS, GraphTrackerNet

GRAPH_MODELS = list(VARIANTS)                      # A_GNN, B_CA, C_NW, D_Full
BASELINES = ["CNN", "ResNet18", "SwinUNETR", "nnUNet"]
ALL_MODELS = BASELINES + GRAPH_MODELS
PROPOSED = "D_Full"

LABELS = {
    "CNN": "CNN (same encoder, no graph)",
    "ResNet18": "ResNet-18",
    "SwinUNETR": "SwinUNETR",
    "nnUNet": "nnU-Net (DynUNet, seg.)",
    "A_GNN": "Model A (GNN)",
    "B_CA": "Model B (+CA)",
    "C_NW": "Model C (+NW)",
    "D_Full": "Model D (GraphTrackerNet)",
}


def build_model(name: str, overrides: dict | None = None):
    overrides = dict(overrides or {})
    if name in VARIANTS:
        kw = dict(VARIANTS[name])
        kw.update(overrides)
        return GraphTrackerNet(**kw)
    if name == "GTN":                    # free-form variant used by the ablation scripts
        return GraphTrackerNet(**overrides)
    if name == "CNN":
        return CNNRegressor()
    if name == "ResNet18":
        return ResNet18Regressor()
    if name == "SwinUNETR":
        return SwinUNETRRegressor()
    if name == "nnUNet":
        return NNUNetSeg()
    raise ValueError(f"unknown model {name}")


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    enc = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder."))
    return {"total": total, "encoder": enc, "rest": total - enc}
