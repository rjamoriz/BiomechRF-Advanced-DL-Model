"""CSI preprocessing pipeline (SPECIFICATIONS.md §18).

Implements, in PyTorch (differentiable / batchable, GPU-friendly), the required steps:
amplitude+phase decomposition, phase unwrapping, Hampel outlier filtering, and
per-node/session normalization. Windowing is handled by `training/dataset.py`.

§18.2 sampling-rate limitation: at ~20 Hz the model SHALL NOT claim millisecond-level
foot-contact timing; nothing here performs sub-sample temporal interpolation.
"""
from __future__ import annotations

import torch


def iq_to_amplitude_phase(raw_iq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """§18.1: amplitude = sqrt(I^2+Q^2), phase = atan2(Q, I).

    Args:
        raw_iq: [B, T, N, S, 2] float32, last dim = (I, Q).
    Returns:
        amplitude, phase: each [B, T, N, S] float32.
    """
    i = raw_iq[..., 0]
    q = raw_iq[..., 1]
    amplitude = torch.sqrt(i.pow(2) + q.pow(2) + 1e-12)
    phase = torch.atan2(q, i)
    return amplitude, phase


def unwrap_phase(phase: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Unwrap phase discontinuities of > pi along `dim` (default: subcarrier axis).

    Vectorized cumulative-sum unwrap, equivalent in spirit to numpy.unwrap.
    """
    phase = phase.clone()
    diff = phase.diff(dim=dim)
    two_pi = 2 * torch.pi
    correction = torch.round(diff / two_pi) * two_pi
    # Broadcast cumulative correction back onto every sample after index 0 along dim.
    pad_shape = list(correction.shape)
    pad_shape[dim] = 1
    cumulative = torch.cumsum(correction, dim=dim)
    zeros = torch.zeros(pad_shape, dtype=phase.dtype, device=phase.device)
    cumulative = torch.cat([zeros, cumulative], dim=dim)
    return phase - cumulative


def hampel_filter(x: torch.Tensor, window: int = 5, n_sigmas: float = 3.0, dim: int = 1) -> torch.Tensor:
    """Robust outlier filtering (§18 step 7) using a rolling median + MAD along `dim`.

    Outliers more than `n_sigmas` scaled-MAD from the local median are replaced by the
    local median. Operates independently per (batch, node, subcarrier) along `dim` (time).
    """
    x = x.movedim(dim, -1)
    orig_shape = x.shape
    flat = x.reshape(-1, orig_shape[-1])

    pad = window // 2
    padded = torch.nn.functional.pad(flat.unsqueeze(1), (pad, pad), mode="replicate").squeeze(1)
    unfolded = padded.unfold(-1, window, 1)  # [.., T, window]

    median = unfolded.median(dim=-1).values
    mad = (unfolded - median.unsqueeze(-1)).abs().median(dim=-1).values
    scaled_mad = 1.4826 * mad
    threshold = n_sigmas * scaled_mad
    is_outlier = (flat - median).abs() > threshold.clamp_min(1e-6)
    cleaned = torch.where(is_outlier, median, flat)

    return cleaned.reshape(orig_shape).movedim(-1, dim)


def normalize_per_node(
    amplitude: torch.Tensor,
    baseline_mean: torch.Tensor | None = None,
    baseline_std: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """§18 step 8: normalize per node/session using baseline statistics.

    If no baseline stats are supplied, computes them from the current batch (useful for
    quick experimentation) but production code SHOULD pass in stored session-baseline
    stats so raw/filtered/normalized representations remain reproducible (§18.1).

    Args:
        amplitude: [B, T, N, S]
    Returns:
        normalized amplitude [B, T, N, S], mean [N], std [N] (for reuse/inversion).
    """
    if baseline_mean is None:
        baseline_mean = amplitude.mean(dim=(0, 1, 3))
    if baseline_std is None:
        baseline_std = amplitude.std(dim=(0, 1, 3)).clamp_min(eps)

    mean = baseline_mean.view(1, 1, -1, 1)
    std = baseline_std.view(1, 1, -1, 1)
    normalized = (amplitude - mean) / std
    return normalized, baseline_mean, baseline_std


def quality_score(
    node_mask: torch.Tensor,
    subcarrier_mask: torch.Tensor,
    rssi_like: torch.Tensor | None = None,
) -> torch.Tensor:
    """§18 step 13: cheap per-timestep signal-quality / OOD-adjacent feature.

    Combines the fraction of present nodes and valid subcarriers into [0, 1]. This is a
    placeholder "signal confidence" proxy — real deployments SHOULD also fold in RSSI and
    an OOD detector (§17 uncertainty/OOD head) before treating this as authoritative.

    Args:
        node_mask: [B, T, N] bool
        subcarrier_mask: [B, T, N, S] bool
    Returns:
        quality_score: [B, T] float32 in [0, 1]
    """
    node_fraction = node_mask.float().mean(dim=-1)
    subcarrier_fraction = subcarrier_mask.float().mean(dim=(-2, -1))
    score = 0.5 * node_fraction + 0.5 * subcarrier_fraction
    if rssi_like is not None:
        rssi_norm = torch.sigmoid(rssi_like)
        score = 0.7 * score + 0.3 * rssi_norm
    return score.clamp(0.0, 1.0)
