"""Multi-task output heads (SPECIFICATIONS.md §17 diagram, §19 biomechanical outputs).

Each head is a small MLP over the temporal-backbone sequence [B, T, D]. Heads are kept
separate (rather than one monolithic output layer) so the required training progression
in §17.2 can freeze/unfreeze or loss-weight individual heads independently.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class ActivityHead(nn.Module):
    """empty / present / moving / walking / running (§17.2 steps 2-3)."""

    CLASSES = ("empty", "present_static", "walking", "running")

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, len(self.CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)  # [B, T, 4] logits


class CadenceHead(nn.Module):
    """Steps per minute (§17.2 step 4)."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(self.mlp(x)).squeeze(-1)  # [B, T], >= 0


class GaitPhaseHead(nn.Module):
    """Continuous gait-cycle phase encoded as (sin, cos) to avoid 0/2pi discontinuity
    (§17.2 step 5)."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.mlp(x)
        return nn.functional.normalize(raw, dim=-1)  # unit circle [B, T, 2]


class StanceFlightHead(nn.Module):
    """P(stance), P(flight) per side-agnostic estimate; left/right handled by
    `LeftRightPhaseHead` (§17.2 steps 6-7)."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(x))  # [B, T, 2] in (0, 1)


class LeftRightPhaseHead(nn.Module):
    """Left/right phase assignment probability (§17.2 step 6)."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(x)).squeeze(-1)  # [B, T] -> P(left in stance)


class PoseHead(nn.Module):
    """3D RF-estimated skeleton keypoints + per-keypoint confidence (§17.2 steps 8-9)."""

    def __init__(self, embedding_dim: int, num_keypoints: int = 17, hidden_dim: int = 128) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.coord_mlp = _mlp(embedding_dim, hidden_dim, num_keypoints * 3)
        self.confidence_mlp = _mlp(embedding_dim, hidden_dim, num_keypoints)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        keypoints = self.coord_mlp(x).view(b, t, self.num_keypoints, 3)
        confidence = torch.sigmoid(self.confidence_mlp(x))  # [B, T, J]
        return keypoints, confidence


class AsymmetryHead(nn.Module):
    """Left/right temporal asymmetry + stride variability proxies (§19.2)."""

    def __init__(self, embedding_dim: int, feature_dim: int = 8, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)  # [B, T, K] biomechanical-proxy features


class FatigueDriftHead(nn.Module):
    """Scalar fatigue-drift proxy relative to the start of the session (§19.1)."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)  # [B, T], unbounded drift score


class UncertaintyHead(nn.Module):
    """Model confidence / out-of-distribution head (§17 diagram).

    Distinct from `quality_score` in preprocessing (which is *signal* confidence derived
    from packet/subcarrier completeness); this is *model* confidence in its own outputs.
    """

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(embedding_dim, hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(x)).squeeze(-1)  # [B, T] in (0, 1)
