"""
Tumour-centric graph layouts and adjacency matrices.

A layout is a list of nodes, each with an offset (dx, dy) measured in units of
the tumour radius r, and a group: "tumour", "peri" or "outer". Node positions
in the image are   anchor + r * (dx, dy)   where the anchor is the estimated
tumour centre. Because positions are relative to the tumour, the graph scales
with tumour size.

Proposed configuration ("4+8"), as described in Section 3.4 of the paper:
  * 4 tumour nodes on the superior / inferior / left / right boundary regions
    (offset TUMOUR_OFFSET * r along each axis)
  * 4 peri-tumoural nodes at 0, 90, 180, 270 degrees at PERI_R * r
  * 4 outer-context nodes on the diagonals at OUTER_R * r

All alternatives used in the graph-configuration study (R1.2, R1.6) are
defined here too, so that every variant is built by the same code.
"""

from __future__ import annotations

import math

import numpy as np
import torch

TUMOUR_OFFSET = 0.65   # centre of the outer 25% band of a disc lies at about 0.65 r
PERI_R = 2.0
OUTER_R = 3.5

CARDINAL = [(0, -1), (0, 1), (-1, 0), (1, 0)]                      # superior, inferior, left, right
_H = 1 / math.sqrt(2)
DIAGONAL = [(_H, -_H), (-_H, -_H), (_H, _H), (-_H, _H)]            # NE, NW, SE, SW (image y points down)
EIGHT = CARDINAL + DIAGONAL


def make_layout(config: str = "4+8", peri_r: float = PERI_R, outer_r: float = OUTER_R,
                tumour_offset: float = TUMOUR_OFFSET) -> list[dict]:
    """Returns [{"dx", "dy", "group"}]. Tumour nodes always come first."""
    def ring(dirs, rad, group):
        return [{"dx": d[0] * rad, "dy": d[1] * rad, "group": group} for d in dirs]

    if config == "4+8":
        return ring(CARDINAL, tumour_offset, "tumour") + ring(CARDINAL, peri_r, "peri") + ring(DIAGONAL, outer_r, "outer")
    if config == "1+8":
        return [{"dx": 0.0, "dy": 0.0, "group": "tumour"}] + ring(CARDINAL, peri_r, "peri") + ring(DIAGONAL, outer_r, "outer")
    if config == "4+4peri":
        return ring(CARDINAL, tumour_offset, "tumour") + ring(CARDINAL, peri_r, "peri")
    if config == "4+4outer":
        return ring(CARDINAL, tumour_offset, "tumour") + ring(DIAGONAL, outer_r, "outer")
    if config == "4+16":
        return ring(CARDINAL, tumour_offset, "tumour") + ring(EIGHT, peri_r, "peri") + ring(EIGHT, outer_r, "outer")
    if config == "8+8":
        return ring(EIGHT, tumour_offset, "tumour") + ring(CARDINAL, peri_r, "peri") + ring(DIAGONAL, outer_r, "outer")
    raise ValueError(f"unknown layout '{config}'")


LAYOUTS = ["1+8", "4+4peri", "4+4outer", "4+8", "4+16", "8+8"]


def build_adjacency(layout: list[dict], connectivity: str = "star", k: int = 3) -> torch.Tensor:
    """
    Binary adjacency (N, N) without self loops.

    star        : tumour nodes fully connected to each other; every context node
                  connected to every tumour node; no context-context edges.
                  (the proposed star topology centred on the tumour)
    full        : every pair of nodes connected
    knn         : each node connected to its k nearest nodes in the layout (symmetrised)
    tumour_only : only tumour-tumour edges; context nodes are isolated
    """
    N = len(layout)
    is_t = np.array([n["group"] == "tumour" for n in layout])
    A = np.zeros((N, N), np.float32)
    if connectivity == "star":
        A[np.ix_(is_t, is_t)] = 1
        A[np.ix_(is_t, ~is_t)] = 1
        A[np.ix_(~is_t, is_t)] = 1
    elif connectivity == "full":
        A[:] = 1
    elif connectivity == "knn":
        P = np.array([[n["dx"], n["dy"]] for n in layout])
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        for i in range(N):
            for j in np.argsort(D[i])[:k]:
                A[i, j] = A[j, i] = 1
    elif connectivity == "tumour_only":
        A[np.ix_(is_t, is_t)] = 1
    else:
        raise ValueError(connectivity)
    np.fill_diagonal(A, 0)
    return torch.from_numpy(A)


def normalise_adjacency(A: torch.Tensor) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2  (Eq. 5)."""
    A_hat = A + torch.eye(A.shape[0], device=A.device)
    d = A_hat.sum(1)
    D = torch.diag(d.pow(-0.5))
    return D @ A_hat @ D


def edge_list(A: torch.Tensor) -> list[tuple[int, int]]:
    """Undirected edge list, for the Methods section and the adjacency figure."""
    idx = torch.nonzero(torch.triu(A, 1)).tolist()
    return [tuple(e) for e in idx]
