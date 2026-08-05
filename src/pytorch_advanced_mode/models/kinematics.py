"""3D body coordinate system and joint kinematics (SPECIFICATIONS.md §19.4: "Joint-angle
definition" — coordinate frame, positive rotation direction, anatomical vs technical angles).

This is the missing piece between raw model output (`keypoints: [B, T, J, 3]`, an
arbitrary/world coordinate system) and biomechanically meaningful numbers (joint angles in
degrees, vertical oscillation in metres, stride displacement, limb velocity).

--------------------------------------------------------------------------------------
1. Keypoint layout (§17: "model SHOULD use 3D keypoints internally")
--------------------------------------------------------------------------------------
`BiomechRfNet`'s `PoseHead` outputs 17 unordered 3D points — the network only learns
*an* ordering if you supervise it with labels in a fixed order. `KEYPOINT_NAMES` below is
that fixed order: the standard COCO-17 convention (pelvis is *not* one of the 17 raw
points — it's derived as the midpoint of left/right hip, which is standard practice and
matches ISB pelvis-frame construction from ASIS landmarks).

--------------------------------------------------------------------------------------
2. World frame vs body (pelvis) frame
--------------------------------------------------------------------------------------
"World" coordinates come from `NodeGeometry` (see data/schema.py): X = mediolateral room
axis, Y = anteroposterior room axis (the direction the treadmill/runway points), Z =
vertical (already "up" by construction of the 4-node geometry in §6). Raw model keypoints
should be interpreted in this frame.

A body-relative (pelvis) frame is built per-timestep by:
  1. translating the origin to the pelvis centre (removes the runner's absolute position
     on the treadmill / any residual RF-frame drift);
  2. rotating about the vertical (Z) axis only, so the local X axis always points from
     right hip -> left hip (mediolateral) and local Y always points "forward" (the
     runner's heading), regardless of which way they're actually facing the nodes.

This is what lets you compute "vertical oscillation", "lateral sway", and "left/right
asymmetry" as *runner-relative* quantities instead of numbers that depend on which way
the athlete happened to be facing the 4 fixed nodes that day.

Joint *angles* (knee flexion, hip flexion proxy) do NOT need either frame — the angle
between two vectors is the same no matter which coordinate system you compute it in, so
`joint_angle_deg` works directly on raw model output.
"""
from __future__ import annotations

import torch

# Standard COCO-17 order. Index 11/12 = left/right hip, 13/14 = left/right knee,
# 15/16 = left/right ankle — the joints this product cares about most (§19.2/§19.3).
KEYPOINT_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
KEYPOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(KEYPOINT_NAMES)}


def _kp(keypoints: torch.Tensor, name: str) -> torch.Tensor:
    """Select one named keypoint: [..., J, 3] -> [..., 3]."""
    return keypoints[..., KEYPOINT_INDEX[name], :]


def pelvis_center(keypoints: torch.Tensor) -> torch.Tensor:
    """Midpoint of left/right hip. [B, T, J, 3] -> [B, T, 3]."""
    return 0.5 * (_kp(keypoints, "left_hip") + _kp(keypoints, "right_hip"))


def shoulder_center(keypoints: torch.Tensor) -> torch.Tensor:
    """Midpoint of left/right shoulder ("trunk top"). [B, T, J, 3] -> [B, T, 3]."""
    return 0.5 * (_kp(keypoints, "left_shoulder") + _kp(keypoints, "right_shoulder"))


def joint_angle_deg(
    proximal: torch.Tensor, joint: torch.Tensor, distal: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Angle at `joint` between the rays (joint->proximal) and (joint->distal), in degrees.

    Frame-independent: works whether the three points are in world or pelvis coordinates.
    180 degrees = fully extended/straight; smaller values = more flexed. This is the
    *technical* joint angle (raw 3-point geometric angle) — §19.4 requires the system to
    state which convention is used, and to distinguish this from any true *anatomical*
    angle convention (which would need axis-specific decomposition, e.g. flexion vs.
    ab/adduction vs. rotation — out of scope for a 3-point estimate from 17 RF-estimated
    keypoints).

    Args:
        proximal, joint, distal: [..., 3]
    Returns:
        angle_deg: [...]
    """
    v1 = proximal - joint
    v2 = distal - joint
    cos_theta = (v1 * v2).sum(dim=-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + eps)
    cos_theta = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.rad2deg(torch.acos(cos_theta))


def knee_flexion_angle_deg(keypoints: torch.Tensor, side: str) -> torch.Tensor:
    """Knee angle from hip-knee-ankle. 180deg = straight leg, decreasing = more flexed.

    Args:
        keypoints: [B, T, J, 3]
        side: "left" or "right"
    Returns:
        [B, T] degrees
    """
    hip = _kp(keypoints, f"{side}_hip")
    knee = _kp(keypoints, f"{side}_knee")
    ankle = _kp(keypoints, f"{side}_ankle")
    return joint_angle_deg(hip, knee, ankle)


def hip_flexion_proxy_deg(keypoints: torch.Tensor, side: str) -> torch.Tensor:
    """Hip angle proxy from shoulder-hip-knee (trunk axis vs. thigh axis).

    True anatomical hip flexion is defined relative to the trunk's long axis; using the
    shoulder-hip vector as a trunk-axis stand-in is a documented proxy, not a validated
    clinical angle (§2.1: "joint-motion estimate", not "direct measurement").
    """
    shoulder = _kp(keypoints, f"{side}_shoulder")
    hip = _kp(keypoints, f"{side}_hip")
    knee = _kp(keypoints, f"{side}_knee")
    return joint_angle_deg(shoulder, hip, knee)


def build_pelvis_frame(keypoints: torch.Tensor, eps: float = 1e-8) -> dict[str, torch.Tensor]:
    """Build the per-timestep pelvis-attached frame described in the module docstring.

    Args:
        keypoints: [B, T, J, 3] in world coordinates (Z assumed vertical/up, per
            `NodeGeometry`'s convention — see §6).
    Returns:
        origin_world:  [B, T, 3]    pelvis centre in world coordinates
        x_axis_world:  [B, T, 3]    unit mediolateral axis (right_hip -> left_hip), world
        y_axis_world:  [B, T, 3]    unit anteroposterior ("forward") axis, world
        z_axis_world:  [B, T, 3]    unit vertical axis (== world Z, by construction)
        heading_deg:   [B, T]       yaw of x_axis_world relative to world +X, degrees
    """
    origin = pelvis_center(keypoints)
    left_hip = _kp(keypoints, "left_hip")
    right_hip = _kp(keypoints, "right_hip")

    z_axis = torch.zeros_like(origin)
    z_axis[..., 2] = 1.0  # world "up" is the pelvis frame's "up" too (no trunk tilt here)

    x_axis = left_hip - right_hip
    x_axis = x_axis - (x_axis * z_axis).sum(dim=-1, keepdim=True) * z_axis  # project to horizontal
    x_axis = x_axis / (x_axis.norm(dim=-1, keepdim=True) + eps)

    y_axis = torch.cross(z_axis, x_axis, dim=-1)  # right-handed: forward = up cross mediolateral
    y_axis = y_axis / (y_axis.norm(dim=-1, keepdim=True) + eps)

    heading_deg = torch.rad2deg(torch.atan2(x_axis[..., 1], x_axis[..., 0]))

    return {
        "origin_world": origin,
        "x_axis_world": x_axis,
        "y_axis_world": y_axis,
        "z_axis_world": z_axis,
        "heading_deg": heading_deg,
    }


def world_to_pelvis_frame(keypoints: torch.Tensor, frame: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    """Express every keypoint relative to the pelvis-attached frame (§19.2 "pelvis centre
    trajectory", "trunk lean and lateral sway").

    Args:
        keypoints: [B, T, J, 3] world coordinates.
        frame: output of `build_pelvis_frame(keypoints)`; computed internally if omitted.
    Returns:
        keypoints_local: [B, T, J, 3] where [..., 0] = mediolateral, [..., 1] =
            anteroposterior, [..., 2] = vertical, all relative to the pelvis centre.
    """
    if frame is None:
        frame = build_pelvis_frame(keypoints)

    centered = keypoints - frame["origin_world"].unsqueeze(-2)  # [B, T, J, 3]
    x_local = (centered * frame["x_axis_world"].unsqueeze(-2)).sum(dim=-1)
    y_local = (centered * frame["y_axis_world"].unsqueeze(-2)).sum(dim=-1)
    z_local = (centered * frame["z_axis_world"].unsqueeze(-2)).sum(dim=-1)
    return torch.stack([x_local, y_local, z_local], dim=-1)


def finite_difference_derivative(positions: torch.Tensor, sample_rate_hz: float) -> torch.Tensor:
    """Central-difference velocity (or acceleration, if fed a velocity tensor) along the
    time axis (assumed dim=1: [B, T, ...]).

    §18.2 applies: at ~20 Hz this is a coarse estimate, not sub-frame-accurate timing.
    Edge frames use a one-sided (forward/backward) difference instead of being dropped,
    so the output keeps the same T as the input.
    """
    dt = 1.0 / sample_rate_hz
    velocity = torch.zeros_like(positions)
    velocity[:, 1:-1] = (positions[:, 2:] - positions[:, :-2]) / (2 * dt)
    velocity[:, 0] = (positions[:, 1] - positions[:, 0]) / dt
    velocity[:, -1] = (positions[:, -1] - positions[:, -2]) / dt
    return velocity


def vertical_oscillation(pelvis_world: torch.Tensor) -> torch.Tensor:
    """§19.2 "vertical oscillation proxy": peak-to-peak pelvis height variation per window.

    Args:
        pelvis_world: [B, T, 3] (use `pelvis_center(keypoints)`)
    Returns:
        [B] metres (or whatever unit the keypoints are already in)
    """
    z = pelvis_world[..., 2]
    return z.max(dim=1).values - z.min(dim=1).values


def left_right_asymmetry(left_series: torch.Tensor, right_series: torch.Tensor) -> torch.Tensor:
    """Generic left/right temporal-asymmetry proxy (§19.2): normalized mean absolute
    difference between two per-timestep scalar series (e.g. left vs. right knee-flexion
    range, stance duration, ...).

    Args:
        left_series, right_series: [B, T]
    Returns:
        [B] in [0, +inf), 0 = perfectly symmetric
    """
    denom = (left_series.abs() + right_series.abs()).mean(dim=1) + 1e-8
    return (left_series - right_series).abs().mean(dim=1) / denom
