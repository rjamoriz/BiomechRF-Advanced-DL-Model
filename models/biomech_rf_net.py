"""Full Biomechanic RF model: raw 4-node CSI -> multi-task biomechanical outputs.

Assembles preprocessing + CsiEncoder + CrossNodeAttention + TemporalGaitTransformer +
all heads into the single pipeline diagrammed in SPECIFICATIONS.md §17, matching the
§17.1 tensor contract exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..preprocessing.csi_preprocessing import iq_to_amplitude_phase, normalize_per_node, quality_score
from .cross_node_attention import CrossNodeAttention
from .csi_encoder import CsiEncoder
from .heads import (
    ActivityHead,
    AsymmetryHead,
    CadenceHead,
    FatigueDriftHead,
    GaitPhaseHead,
    LeftRightPhaseHead,
    PoseHead,
    StanceFlightHead,
    UncertaintyHead,
)
from .temporal_backbone import TemporalGaitTransformer


class BiomechRfNet(nn.Module):
    """§17 product-specific ML architecture, end to end."""

    def __init__(
        self,
        num_subcarriers: int = 56,
        embedding_dim: int = 128,
        num_keypoints: int = 17,
        asymmetry_feature_dim: int = 8,
        encoder_conv_channels: tuple[int, ...] = (32, 64, 128),
        cross_attn_heads: int = 4,
        temporal_layers: int = 4,
        temporal_heads: int = 8,
        temporal_ff_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = CsiEncoder(
            num_subcarriers=num_subcarriers,
            embedding_dim=embedding_dim,
            conv_channels=encoder_conv_channels,
            dropout=dropout,
        )
        self.cross_node_attention = CrossNodeAttention(
            embedding_dim=embedding_dim, num_heads=cross_attn_heads, dropout=dropout
        )
        self.treadmill_proj = nn.Linear(2, embedding_dim)
        self.backbone = TemporalGaitTransformer(
            embedding_dim=embedding_dim,
            num_layers=temporal_layers,
            num_heads=temporal_heads,
            ff_dim=temporal_ff_dim,
            dropout=dropout,
        )

        self.activity_head = ActivityHead(embedding_dim)
        self.cadence_head = CadenceHead(embedding_dim)
        self.gait_phase_head = GaitPhaseHead(embedding_dim)
        self.stance_flight_head = StanceFlightHead(embedding_dim)
        self.lr_phase_head = LeftRightPhaseHead(embedding_dim)
        self.pose_head = PoseHead(embedding_dim, num_keypoints=num_keypoints)
        self.asymmetry_head = AsymmetryHead(embedding_dim, feature_dim=asymmetry_feature_dim)
        self.fatigue_drift_head = FatigueDriftHead(embedding_dim)
        self.uncertainty_head = UncertaintyHead(embedding_dim)

    def encode_context(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared encoder -> cross-node attention -> temporal backbone path, with no task
        heads attached. Used by both `forward()` and self-supervised pretraining
        (`training/contrastive.py`) so the two never drift out of sync.

        Returns:
            context: [B, T, D] temporally-contextualized scene embedding
            key_padding_mask: [B, T] bool, True where no node was present at all
        """
        raw_iq = batch["raw_iq"]
        node_mask = batch["node_mask"]
        subcarrier_mask = batch["subcarrier_mask"]
        node_geometry = batch["node_geometry"]
        treadmill = batch["treadmill"]

        amplitude, phase = iq_to_amplitude_phase(raw_iq)
        amplitude, _, _ = normalize_per_node(amplitude)

        valid_fraction = subcarrier_mask.float().mean(dim=-1, keepdim=True)  # [B, T, N, 1]
        node_present = node_mask.float().unsqueeze(-1)  # [B, T, N, 1]
        node_quality = torch.cat([node_present, valid_fraction], dim=-1)  # [B, T, N, 2]

        node_embeddings = self.encoder(amplitude, phase, node_quality)  # [B, T, N, D]
        # Zero out embeddings for absent nodes so cross-node attention down-weights them.
        node_embeddings = node_embeddings * node_present

        fused = self.cross_node_attention(node_embeddings, node_geometry)  # [B, T, D]
        fused = fused + self.treadmill_proj(treadmill)

        key_padding_mask = ~node_mask.any(dim=-1)  # [B, T]: True where no node present at all
        context = self.backbone(fused, key_padding_mask=key_padding_mask)  # [B, T, D]
        return context, key_padding_mask

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Args (see data/synthetic.py for exact shapes, matching §17.1):
            batch["raw_iq"]:          [B, T, N, S, 2]
            batch["node_mask"]:       [B, T, N] bool
            batch["subcarrier_mask"]: [B, T, N, S] bool
            batch["node_geometry"]:   [N, 6]
            batch["treadmill"]:       [B, T, F]

        Returns: dict matching §17.1 "Outputs" plus activity/lr_phase/fatigue/uncertainty
        (extra heads needed for §17.2's staged training but not in the minimal contract).
        """
        context, _key_padding_mask = self.encode_context(batch)
        node_mask = batch["node_mask"]
        subcarrier_mask = batch["subcarrier_mask"]

        keypoints, keypoint_confidence = self.pose_head(context)
        sig_quality = quality_score(node_mask, subcarrier_mask)

        return {
            # §17.1 required outputs
            "cadence_spm": self.cadence_head(context),
            "gait_phase_sin_cos": self.gait_phase_head(context),
            "stance_probability": self.stance_flight_head(context),
            "keypoints": keypoints,
            "keypoint_confidence": keypoint_confidence,
            "asymmetry_features": self.asymmetry_head(context),
            "quality_score": sig_quality,
            # additional heads used by the §17.2 staged training progression
            "activity_logits": self.activity_head(context),
            "left_right_phase": self.lr_phase_head(context),
            "fatigue_drift": self.fatigue_drift_head(context),
            "model_confidence": self.uncertainty_head(context),
        }
