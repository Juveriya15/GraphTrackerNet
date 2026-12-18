"""
GraphTrackerNet, rebuilt so that the whole pipeline is trained end to end and
never sees the ground-truth mask at test time.

    image (1 x S x S)
      -> CNN encoder                     F: 128 x 16 x 16          (Eq. 1)
      -> coarse head                     anchor centre (soft-argmax of a heatmap)
                                         + tumour radius estimate
      -> tumour-centric graph            node positions = anchor + r * layout
                                         node features  = bilinear samples of F  (Eq. 2)
      -> proximity-aware node weighting  (Eq. 3)
      -> channel attention               (Eq. 4)
      -> GCN / GAT layers                (Eq. 5)
      -> readout over tumour nodes -> localisation head (current centroid)
                                   -> forecasting head  (next-frame centroid)   (Eq. 6)

Fix relative to the submitted version (Phase 0): the old graphs were built
offline from the ground-truth tumour pixels of the frame being predicted, so
the node positions already encoded the answer. Here the graph is centred on
the model's own coarse estimate. A ground-truth anchor is used only
  * during training, as jittered teacher forcing, and
  * in the explicitly labelled "oracle anchor" reference experiment.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from gtn.graph import build_adjacency, make_layout, normalise_adjacency

# ----------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------


class Encoder(nn.Module):
    """Lightweight CNN: IMG_SIZE -> 128 x 16 x 16 with log2(IMG_SIZE/16) stride-2 stages."""

    def __init__(self, img_size: int = C.IMG_SIZE, out_dim: int = C.FEAT_DIM, grid: int = C.FEAT_GRID):
        super().__init__()
        n = int(round(math.log2(img_size / grid)))
        assert 2 ** n * grid == img_size, f"IMG_SIZE must be 16 * 2^k, got {img_size}"
        chans = [max(16, out_dim >> (n - 1 - i)) for i in range(n)] if n > 0 else [out_dim]
        layers = [nn.Conv2d(1, chans[0] // 2 if n > 0 else out_dim, 3, padding=1, bias=False),
                  nn.BatchNorm2d(chans[0] // 2 if n > 0 else out_dim), nn.ReLU(inplace=True)]
        c_in = chans[0] // 2 if n > 0 else out_dim
        for c in chans[:n]:
            layers += [nn.Conv2d(c_in, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            c_in = c
        if c_in != out_dim:
            layers += [nn.Conv2d(c_in, out_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def soft_argmax(logits: torch.Tensor) -> torch.Tensor:
    """(B,1,h,w) -> (B,2) normalised (x, y) of the expected cell centre."""
    B, _, h, w = logits.shape
    p = logits.flatten(1).softmax(-1).view(B, h, w)
    xs = (torch.arange(w, device=logits.device) + 0.5) / w
    ys = (torch.arange(h, device=logits.device) + 0.5) / h
    return torch.stack([(p.sum(1) * xs).sum(-1), (p.sum(2) * ys).sum(-1)], -1)


class CoarseHead(nn.Module):
    def __init__(self, dim=C.FEAT_DIM):
        super().__init__()
        self.heat = nn.Sequential(nn.Conv2d(dim, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.rad = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

    def forward(self, Fm):
        centre = soft_argmax(self.heat(Fm))
        radius = F.softplus(self.rad(Fm.mean((2, 3)))).squeeze(-1) + 0.005
        return centre, radius


# ----------------------------------------------------------------------------
# Graph layers (dense: the graph has at most a few hundred nodes)
# ----------------------------------------------------------------------------


class DenseGCN(nn.Module):
    def __init__(self, d_in, d_out, A_norm):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.register_buffer("A", A_norm)

    def forward(self, x):
        return self.A @ self.lin(x)


class DenseGAT(nn.Module):
    def __init__(self, d_in, d_out, A):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(d_out) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(d_out) * 0.1)
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.register_buffer("mask", (A + torch.eye(A.shape[0])) > 0)

    def forward(self, x):
        h = self.lin(x)                                            # B,N,D
        e = (h @ self.a_dst)[..., :, None] + (h @ self.a_src)[..., None, :]
        e = F.leaky_relu(e, 0.2).masked_fill(~self.mask, float("-inf"))
        return e.softmax(-1) @ h + self.bias


class SEAttention(nn.Module):
    """Squeeze-and-excitation over channels, squeezing across graph nodes."""

    def __init__(self, dim, red=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim // red), nn.ReLU(inplace=True), nn.Linear(dim // red, dim))

    def forward(self, x):
        return x * torch.sigmoid(self.fc(x.mean(1)))[:, None, :]


# ----------------------------------------------------------------------------
# GraphTrackerNet
# ----------------------------------------------------------------------------


class GraphTrackerNet(nn.Module):
    kind = "graph"
    supports_forecast = True

    def __init__(self, layout: str = "4+8", peri_r: float = 2.0, outer_r: float = 3.5,
                 connectivity: str = "star", depth: int = 2, conv: str = "gcn",
                 attention: str = "vector", weighting: str = "exp", hidden: int = 64,
                 dropout: float = 0.3, weight_tau: float = 1.0):
        super().__init__()
        self.encoder = Encoder()
        self.coarse = CoarseHead()
        self.layout_name = layout
        self.attention_type = attention
        self.weighting = weighting
        self.weight_tau = weight_tau
        self.dropout = dropout

        if layout == "grid":
            g = C.FEAT_GRID
            ys, xs = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
            cells = torch.stack([(xs.flatten() + 0.5) / g, (ys.flatten() + 0.5) / g], -1)
            self.register_buffer("cells", cells)
            A = ((cells[:, None] - cells[None]).abs().max(-1).values <= 1.01 / g).float()
            A.fill_diagonal_(0)
            self.groups = ["grid"] * len(cells)
        else:
            nodes = make_layout(layout, peri_r, outer_r)
            self.register_buffer("offsets", torch.tensor([[n["dx"], n["dy"]] for n in nodes], dtype=torch.float32))
            self.groups = [n["group"] for n in nodes]
            A = build_adjacency(nodes, connectivity)
        self.register_buffer("adj", A)
        N = A.shape[0]
        self.register_buffer("is_tumour", torch.tensor([g == "tumour" for g in self.groups]))

        if attention == "vector":
            self.channel_att = nn.Parameter(torch.zeros(C.FEAT_DIM))   # sigmoid(0)=0.5 start
        elif attention == "se":
            self.se = SEAttention(C.FEAT_DIM)
        if weighting == "learn":
            self.node_w = nn.Parameter(torch.zeros(N))

        dims = [C.FEAT_DIM] + [C.FEAT_DIM] * (depth - 1) + [hidden] if depth > 0 else [C.FEAT_DIM]
        A_norm = normalise_adjacency(A)
        layer = (lambda a, b: DenseGCN(a, b, A_norm)) if conv == "gcn" else (lambda a, b: DenseGAT(a, b, A))
        self.layers = nn.ModuleList([layer(dims[i], dims[i + 1]) for i in range(depth)])
        out_dim = dims[-1]
        self.loc_head = nn.Sequential(nn.Linear(out_dim, 32), nn.ReLU(inplace=True), nn.Linear(32, 2))
        self.fore_head = nn.Sequential(nn.Linear(out_dim, 32), nn.ReLU(inplace=True), nn.Linear(32, 2))

    # ------------------------------------------------------------------
    def channel_weights(self):
        if self.attention_type == "vector":
            return torch.sigmoid(self.channel_att)
        return None

    def node_weights(self, pos, anchor):
        B, N, _ = pos.shape
        w = torch.ones(B, N, device=pos.device)
        if self.layout_name == "grid" or self.weighting == "none":
            return w
        ctx = ~self.is_tumour
        if self.weighting == "learn":
            lw = F.softplus(self.node_w)[None].expand(B, N)
            return torch.where(ctx[None], lw / F.softplus(self.node_w)[ctx].mean(), w)
        d = (pos - anchor[:, None]).norm(dim=-1) * C.FEAT_GRID          # distance in feature-map cells
        if self.weighting == "exp":                                    # Eq. 3, scaled to mean 1 over context nodes
            cw = torch.softmax(-d[:, ctx] / self.weight_tau, -1) * int(ctx.sum())
        elif self.weighting == "inv":
            cw = 1 / (1 + d[:, ctx])
            cw = cw / cw.mean(-1, keepdim=True)
        else:
            raise ValueError(self.weighting)
        w = w.clone()
        w[:, ctx] = cw
        return w

    # ------------------------------------------------------------------
    def forward(self, img, anchor=None, radius=None, teacher=None, mask_nodes=None):
        """
        anchor / radius : force the graph centre (oracle reference experiment only)
        teacher         : (gt_centre, gt_radius, p) for jittered teacher forcing in training
        mask_nodes      : "tumour" or "context" -> zero those node features (node masking analysis)
        """
        Fm = self.encoder(img)
        coarse, r_pred = self.coarse(Fm)
        if anchor is None:
            anchor = coarse.detach()
            r_use = r_pred.detach()
            if teacher is not None and self.training:
                gt_c, gt_r, p = teacher
                use = (torch.rand(len(img), device=img.device) < p)
                jit = torch.randn_like(gt_c) * C.ANCHOR_JITTER
                anchor = torch.where(use[:, None], (gt_c + jit).clamp(0, 1), anchor)
                r_use = torch.where(use, gt_r * torch.exp(torch.randn_like(gt_r) * 0.1), r_use)
        else:
            r_use = radius if radius is not None else r_pred.detach()
        r_use = r_use.clamp(0.01, 0.25)

        B = img.shape[0]
        if self.layout_name == "grid":
            pos = self.cells[None].expand(B, -1, -1)
        else:
            pos = anchor[:, None, :] + r_use[:, None, None] * self.offsets[None]
        out_of_view = ((pos < 0) | (pos > 1)).any(-1)
        pos_c = pos.clamp(0, 1)
        grid = (pos_c * 2 - 1)[:, :, None, :]
        x = F.grid_sample(Fm, grid, align_corners=False).squeeze(-1).transpose(1, 2)   # B,N,128

        if mask_nodes == "tumour":
            x = x.masked_fill(self.is_tumour[None, :, None], 0)
        elif mask_nodes == "context":
            x = x.masked_fill(~self.is_tumour[None, :, None], 0)

        w = self.node_weights(pos_c, anchor)
        x = x * w[..., None]
        if self.attention_type == "vector":
            x = x * self.channel_weights()[None, None]
        elif self.attention_type == "se":
            x = self.se(x)

        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
            else:
                x = F.relu(x)

        if self.layout_name == "grid":
            d2 = ((pos - anchor[:, None]) ** 2).sum(-1)
            rw = torch.softmax(-d2 / (2 * r_use[:, None] ** 2), -1)
            z = (rw[..., None] * x).sum(1)
        else:
            z = x[:, self.is_tumour].mean(1)

        return {
            "loc": anchor + self.loc_head(z),
            "fore": anchor + self.fore_head(z),
            "coarse": coarse,
            "radius_pred": r_pred,
            "anchor": anchor,
            "pos": pos,
            "out_of_view": out_of_view,
            "node_w": w,
            "z": z,
        }


# Model variants of Table 2 ---------------------------------------------------
VARIANTS = {
    "A_GNN":  dict(attention="none",   weighting="none"),
    "B_CA":   dict(attention="vector", weighting="none"),
    "C_NW":   dict(attention="none",   weighting="exp"),
    "D_Full": dict(attention="vector", weighting="exp"),
}
