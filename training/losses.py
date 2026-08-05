"""Multi-task losses aligned with the §17.2 staged training progression.

`STAGE_LOSS_KEYS` maps each stage name to the loss terms that should be active (weight >
0) at that stage, so `training/train.py --stage X` only backprops through the heads
relevant to that stage of the required progression, while still running the reused
backbone/encoder end to end.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.kinematics import hip_flexion_proxy_deg, knee_flexion_angle_deg

STAGE_LOSS_KEYS: dict[str, tuple[str, ...]] = {
    "transfer_pretrain": (),  # handled separately in train.py -- no supervised targets used
    "packet_quality": ("quality",),
    "presence": ("quality", "activity"),
    "activity": ("quality", "activity"),
    "cadence": ("quality", "activity", "cadence"),
    "gait_phase": ("quality", "activity", "cadence", "gait_phase"),
    "lr_phase": ("quality", "activity", "cadence", "gait_phase", "lr_phase"),
    "stance_flight": ("quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight"),
    "pelvis_trajectory": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
    ),
    "keypoints": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
    ),
    "joint_angles": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
        "asymmetry", "joint_angles",
    ),
    "biomechanics": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
        "asymmetry", "joint_angles", "fatigue",
    ),
    "baseline_deviation": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
        "asymmetry", "joint_angles", "fatigue",
    ),
    "injury_risk": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
        "asymmetry", "joint_angles", "fatigue",
    ),
    "full": (
        "quality", "activity", "cadence", "gait_phase", "lr_phase", "stance_flight", "pose",
        "asymmetry", "joint_angles", "fatigue",
    ),
}


def compute_losses(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    active_terms: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    """Compute each requested loss term. Missing targets are silently skipped so partial
    synthetic-target dicts (e.g. only `cadence_spm_target`) still work for early stages.
    """
    losses: dict[str, torch.Tensor] = {}

    if "quality" in active_terms and "model_confidence" in outputs and "quality_score" in outputs:
        # Self-supervised regularizer: train the (real, trainable) model-confidence head
        # to track the mask-derived signal-quality proxy. NOTE: `quality_score` itself is
        # a deterministic function of node_mask/subcarrier_mask (see
        # preprocessing/csi_preprocessing.py) with NO trainable parameters and NO
        # gradient path -- comparing it to its own `.detach()` (the previous version of
        # this term) is *always exactly zero* and trains nothing. Targeting the
        # `model_confidence` head (from `UncertaintyHead`, a real trainable head) against
        # `quality_score.detach()` is what actually needs a "quality" loss term to do.
        losses["quality"] = F.mse_loss(outputs["model_confidence"], outputs["quality_score"].detach())

    if "cadence" in active_terms and "cadence_spm_target" in targets:
        losses["cadence"] = F.smooth_l1_loss(outputs["cadence_spm"], targets["cadence_spm_target"])

    if "gait_phase" in active_terms and "gait_phase_target" in targets:
        losses["gait_phase"] = F.mse_loss(outputs["gait_phase_sin_cos"], targets["gait_phase_target"])

    if "activity" in active_terms and "activity_target" in targets:
        logits = outputs["activity_logits"].reshape(-1, outputs["activity_logits"].shape[-1])
        labels = targets["activity_target"].reshape(-1)
        losses["activity"] = F.cross_entropy(logits, labels)

    if "lr_phase" in active_terms and "lr_phase_target" in targets:
        losses["lr_phase"] = F.binary_cross_entropy(
            outputs["left_right_phase"], targets["lr_phase_target"]
        )

    if "stance_flight" in active_terms and "stance_flight_target" in targets:
        losses["stance_flight"] = F.binary_cross_entropy(
            outputs["stance_probability"], targets["stance_flight_target"]
        )

    if "pose" in active_terms and "keypoints_target" in targets:
        pose_error = F.smooth_l1_loss(outputs["keypoints"], targets["keypoints_target"], reduction="none")
        pose_error = pose_error.mean(dim=-1)  # [B, T, J]
        valid = targets.get("keypoints_valid")
        if valid is not None:
            # `RealCsiSessionDataset` marks per-timestep validity (timesteps with no
            # synced reference-system label at all); unmasked timesteps default to
            # zero-filled targets that would otherwise silently corrupt the loss.
            weight = valid.float().unsqueeze(-1).expand_as(pose_error)
            losses["pose"] = (pose_error * weight).sum() / weight.sum().clamp_min(1.0)
        else:
            losses["pose"] = pose_error.mean()

    if "joint_angles" in active_terms and "keypoints_target" in targets:
        valid = targets.get("keypoints_valid")
        angle_terms = []
        for side in ("left", "right"):
            pred_knee = knee_flexion_angle_deg(outputs["keypoints"], side)
            true_knee = knee_flexion_angle_deg(targets["keypoints_target"], side)
            pred_hip = hip_flexion_proxy_deg(outputs["keypoints"], side)
            true_hip = hip_flexion_proxy_deg(targets["keypoints_target"], side)
            angle_terms.append(F.smooth_l1_loss(pred_knee, true_knee, reduction="none"))
            angle_terms.append(F.smooth_l1_loss(pred_hip, true_hip, reduction="none"))
        angle_error = torch.stack(angle_terms, dim=-1)  # [B, T, 4]
        if valid is not None:
            weight = valid.float().unsqueeze(-1).expand_as(angle_error)
            losses["joint_angles"] = (angle_error * weight).sum() / weight.sum().clamp_min(1.0)
        else:
            losses["joint_angles"] = angle_error.mean()
        # Joint angles are in degrees (O(10-100)); down-weight so this term doesn't dwarf
        # the metre-scale "pose" XYZ loss when both are active in the same stage.
        losses["joint_angles"] = losses["joint_angles"] * 0.01

    if "asymmetry" in active_terms and "asymmetry_target" in targets:
        losses["asymmetry"] = F.smooth_l1_loss(
            outputs["asymmetry_features"], targets["asymmetry_target"]
        )

    if "fatigue" in active_terms and "fatigue_target" in targets:
        losses["fatigue"] = F.smooth_l1_loss(outputs["fatigue_drift"], targets["fatigue_target"])

    return losses


def total_loss(losses: dict[str, torch.Tensor]) -> torch.Tensor:
    if not losses:
        raise ValueError("No active loss terms produced a loss (missing targets for this stage?)")
    return torch.stack(list(losses.values())).sum()
