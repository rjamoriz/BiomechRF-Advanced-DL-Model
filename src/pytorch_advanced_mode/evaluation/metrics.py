"""Signal/gait/pose/risk evaluation metrics (SPECIFICATIONS.md §23, §30.2:
"all metrics SHALL be calculated from held-out data").

Kept as plain functions operating on tensors/arrays so they can be reused both in
`pytest` unit tests and in a future held-out evaluation script.
"""
from __future__ import annotations

import torch


def cadence_mae(predicted_spm: torch.Tensor, target_spm: torch.Tensor) -> float:
    """Mean absolute error in steps-per-minute."""
    return (predicted_spm - target_spm).abs().mean().item()


def gait_phase_circular_error_rad(predicted_sin_cos: torch.Tensor, target_sin_cos: torch.Tensor) -> float:
    """Mean absolute circular phase error, in radians, from (sin, cos) representations."""
    pred_angle = torch.atan2(predicted_sin_cos[..., 0], predicted_sin_cos[..., 1])
    target_angle = torch.atan2(target_sin_cos[..., 0], target_sin_cos[..., 1])
    diff = torch.remainder(pred_angle - target_angle + torch.pi, 2 * torch.pi) - torch.pi
    return diff.abs().mean().item()


def pck_at_threshold(
    predicted_keypoints: torch.Tensor,
    target_keypoints: torch.Tensor,
    reference_length: torch.Tensor,
    threshold: float = 0.2,
) -> float:
    """Percentage of Correct Keypoints (PCK@threshold), the standard MM-Fi-style pose
    metric referenced in SPECIFICATIONS.md §16.2/§17.

    Args:
        predicted_keypoints, target_keypoints: [B, T, J, 3]
        reference_length: [B] or [B, T] — e.g. torso length, used to scale the threshold.
        threshold: fraction of reference_length considered "correct".
    """
    error = (predicted_keypoints - target_keypoints).norm(dim=-1)  # [B, T, J]
    while reference_length.dim() < error.dim():
        reference_length = reference_length.unsqueeze(-1)
    correct = (error <= threshold * reference_length).float()
    return correct.mean().item()


def calibration_gap(predicted_probability: torch.Tensor, observed_event_rate: torch.Tensor) -> float:
    """Mean |predicted - observed| gap, a simple calibration diagnostic for the
    injury-risk hazard heads (§21.4: "dashboard SHALL ... display calibration status")."""
    return (predicted_probability - observed_event_rate).abs().mean().item()
