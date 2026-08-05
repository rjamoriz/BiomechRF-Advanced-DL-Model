"""Shared per-node CSI encoder (SPECIFICATIONS.md §17: "Shared per-node CSI encoder").

Consumes preprocessed amplitude + phase (+ a raw-RSSI/signal-quality branch) and produces
a per-node, per-timestep embedding: [B, T, N, embedding_dim].
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CsiEncoder(nn.Module):
    """1D-conv encoder over the subcarrier axis, shared across all four nodes.

    Three input branches (§17 diagram): amplitude, phase, signal-quality. Each subcarrier
    axis is treated as a sequence and reduced via strided/pooled 1D convolutions, then the
    branches are concatenated and projected to `embedding_dim`.
    """

    def __init__(
        self,
        num_subcarriers: int,
        embedding_dim: int = 128,
        conv_channels: tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_subcarriers = num_subcarriers

        def make_branch(in_channels: int) -> nn.Module:
            layers: list[nn.Module] = []
            c_in = in_channels
            for c_out in conv_channels:
                layers += [
                    nn.Conv1d(c_in, c_out, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(c_out),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
                c_in = c_out
            layers.append(nn.AdaptiveAvgPool1d(1))
            return nn.Sequential(*layers)

        self.amplitude_branch = make_branch(1)
        self.phase_branch = make_branch(1)
        self.quality_branch = nn.Sequential(
            nn.Linear(2, conv_channels[-1]),
            nn.GELU(),
        )

        fused_dim = conv_channels[-1] * 3
        self.project = nn.Sequential(
            nn.Linear(fused_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )

    def forward(
        self,
        amplitude: torch.Tensor,
        phase: torch.Tensor,
        node_quality: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            amplitude: [B, T, N, S]
            phase:     [B, T, N, S]
            node_quality: [B, T, N, 2]  e.g. (rssi_norm, valid_subcarrier_fraction)
        Returns:
            embeddings: [B, T, N, embedding_dim]
        """
        b, t, n, s = amplitude.shape
        amp = amplitude.reshape(b * t * n, 1, s)
        ph = phase.reshape(b * t * n, 1, s)

        amp_feat = self.amplitude_branch(amp).squeeze(-1)  # [B*T*N, C]
        ph_feat = self.phase_branch(ph).squeeze(-1)  # [B*T*N, C]
        q_feat = self.quality_branch(node_quality.reshape(b * t * n, -1))  # [B*T*N, C]

        fused = torch.cat([amp_feat, ph_feat, q_feat], dim=-1)
        embedding = self.project(fused)
        return embedding.view(b, t, n, -1)
