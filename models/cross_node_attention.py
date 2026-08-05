"""Cross-node attention with node geometry (SPECIFICATIONS.md §17).

Fuses the four per-node embeddings at each timestep into a single scene embedding,
biasing attention scores by the physical layout of the four ESP32-S3 nodes (§6) so that,
e.g., a node facing the runner's sagittal plane can be weighted differently than one
facing head-on.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossNodeAttention(nn.Module):
    def __init__(self, embedding_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.geometry_proj = nn.Linear(6, embedding_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.pool_query = nn.Parameter(torch.randn(1, 1, embedding_dim) * 0.02)

    def forward(self, node_embeddings: torch.Tensor, node_geometry: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_embeddings: [B, T, N, D]
            node_geometry:   [N, 6] (shared across batch/time)
        Returns:
            fused_embedding: [B, T, D] — one scene-level embedding per timestep.
        """
        b, t, n, d = node_embeddings.shape
        geo_bias = self.geometry_proj(node_geometry)  # [N, D]
        keys_values = node_embeddings + geo_bias.view(1, 1, n, d)
        keys_values = keys_values.reshape(b * t, n, d)

        query = self.pool_query.expand(b * t, 1, d)
        fused, _ = self.attn(query, keys_values, keys_values, need_weights=False)
        fused = self.norm(fused.squeeze(1))
        return fused.view(b, t, d)
