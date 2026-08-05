"""Verifies the 3D body coordinate system and joint-angle math in models/kinematics.py
against known, hand-computable geometric configurations (not just shape checks)."""
from __future__ import annotations

import math

import torch

from pytorch_advanced_mode.models.kinematics import (
    KEYPOINT_INDEX,
    build_pelvis_frame,
    finite_difference_derivative,
    joint_angle_deg,
    knee_flexion_angle_deg,
    left_right_asymmetry,
    pelvis_center,
    vertical_oscillation,
    world_to_pelvis_frame,
)


def _empty_keypoints(batch: int = 1, time: int = 1) -> torch.Tensor:
    return torch.zeros(batch, time, len(KEYPOINT_INDEX), 3)


def test_joint_angle_straight_leg_is_180():
    hip = torch.tensor([[[0.0, 0.0, 1.0]]])
    knee = torch.tensor([[[0.0, 0.0, 0.5]]])
    ankle = torch.tensor([[[0.0, 0.0, 0.0]]])  # hip, knee, ankle colinear -> straight leg
    angle = joint_angle_deg(hip, knee, ankle)
    # acos's derivative diverges near +/-1, so the clamp epsilon costs ~0.03 deg of
    # precision right at colinearity -- harmless for biomechanics-scale angles.
    assert torch.allclose(angle, torch.full_like(angle, 180.0), atol=0.05)


def test_joint_angle_right_angle_bend_is_90():
    # Knee at origin; hip straight up, ankle straight forward -> classic 90-degree bend.
    hip = torch.tensor([[[0.0, 0.0, 1.0]]])
    knee = torch.tensor([[[0.0, 0.0, 0.0]]])
    ankle = torch.tensor([[[1.0, 0.0, 0.0]]])
    angle = joint_angle_deg(hip, knee, ankle)
    assert torch.allclose(angle, torch.full_like(angle, 90.0), atol=1e-3)


def test_knee_flexion_angle_uses_correct_keypoints():
    kp = _empty_keypoints()
    kp[0, 0, KEYPOINT_INDEX["left_hip"]] = torch.tensor([0.0, 0.0, 1.0])
    kp[0, 0, KEYPOINT_INDEX["left_knee"]] = torch.tensor([0.0, 0.0, 0.0])
    kp[0, 0, KEYPOINT_INDEX["left_ankle"]] = torch.tensor([1.0, 0.0, 0.0])
    angle = knee_flexion_angle_deg(kp, side="left")
    assert angle.shape == (1, 1)
    assert torch.allclose(angle, torch.full_like(angle, 90.0), atol=1e-3)


def test_pelvis_frame_mediolateral_axis_points_left_hip_direction():
    kp = _empty_keypoints()
    kp[0, 0, KEYPOINT_INDEX["right_hip"]] = torch.tensor([-0.15, 0.0, 1.0])
    kp[0, 0, KEYPOINT_INDEX["left_hip"]] = torch.tensor([0.15, 0.0, 1.0])

    frame = build_pelvis_frame(kp)
    assert torch.allclose(frame["origin_world"][0, 0], torch.tensor([0.0, 0.0, 1.0]), atol=1e-5)
    # x_axis should point from right hip to left hip: purely +X here, no rotation needed.
    assert torch.allclose(frame["x_axis_world"][0, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(frame["heading_deg"][0, 0], torch.tensor(0.0), atol=1e-3)


def test_pelvis_frame_rotates_with_runner_heading():
    # Runner facing +Y in world coords but rotated 90 deg: hip line now runs along world Y.
    kp = _empty_keypoints()
    kp[0, 0, KEYPOINT_INDEX["right_hip"]] = torch.tensor([0.0, -0.15, 1.0])
    kp[0, 0, KEYPOINT_INDEX["left_hip"]] = torch.tensor([0.0, 0.15, 1.0])

    frame = build_pelvis_frame(kp)
    # x_axis (mediolateral) should now point along world +Y.
    assert torch.allclose(frame["x_axis_world"][0, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-5)
    assert torch.allclose(frame["heading_deg"][0, 0], torch.tensor(90.0), atol=1e-3)


def test_world_to_pelvis_frame_removes_translation():
    kp = _empty_keypoints()
    kp[0, 0, KEYPOINT_INDEX["right_hip"]] = torch.tensor([4.85, 2.0, 1.0])
    kp[0, 0, KEYPOINT_INDEX["left_hip"]] = torch.tensor([5.15, 2.0, 1.0])
    kp[0, 0, KEYPOINT_INDEX["left_ankle"]] = torch.tensor([5.0, 2.0, 0.0])

    local = world_to_pelvis_frame(kp)
    ankle_local = local[0, 0, KEYPOINT_INDEX["left_ankle"]]
    # Ankle is directly below the pelvis centre (5.0, 2.0, 1.0) in world -> (0, 0, -1) locally.
    assert torch.allclose(ankle_local, torch.tensor([0.0, 0.0, -1.0]), atol=1e-4)


def test_vertical_oscillation_matches_peak_to_peak():
    t = torch.linspace(0, 2 * math.pi, steps=50)
    z = 0.05 * torch.sin(t) + 1.0  # 10 cm peak-to-peak oscillation around hip height 1m
    pelvis = torch.zeros(1, 50, 3)
    pelvis[0, :, 2] = z
    osc = vertical_oscillation(pelvis)
    assert torch.allclose(osc, torch.tensor([0.1]), atol=1e-3)


def test_left_right_asymmetry_zero_when_identical():
    series = torch.rand(2, 30)
    assert torch.allclose(left_right_asymmetry(series, series), torch.zeros(2), atol=1e-6)


def test_left_right_asymmetry_positive_when_different():
    left = torch.ones(1, 10) * 90.0
    right = torch.ones(1, 10) * 70.0
    asym = left_right_asymmetry(left, right)
    assert asym.item() > 0.0


def test_finite_difference_derivative_matches_constant_velocity():
    sample_rate_hz = 20.0
    dt = 1.0 / sample_rate_hz
    t = torch.arange(10).float() * dt
    positions = torch.zeros(1, 10, 3)
    positions[0, :, 1] = 3.0 * t  # constant 3 m/s forward velocity

    velocity = finite_difference_derivative(positions, sample_rate_hz)
    assert torch.allclose(velocity[0, 1:-1, 1], torch.full((8,), 3.0), atol=1e-3)


def test_pelvis_center_is_hip_midpoint():
    kp = _empty_keypoints()
    kp[0, 0, KEYPOINT_INDEX["right_hip"]] = torch.tensor([-0.2, 1.0, 0.9])
    kp[0, 0, KEYPOINT_INDEX["left_hip"]] = torch.tensor([0.2, 1.0, 0.9])
    center = pelvis_center(kp)
    assert torch.allclose(center[0, 0], torch.tensor([0.0, 1.0, 0.9]), atol=1e-6)
