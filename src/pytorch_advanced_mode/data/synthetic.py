"""Synthetic 4-node CSI data generator.

Generates physically-plausible-looking (but NOT validated, NOT real) CSI windows so the
model, training loop, and tests can run end-to-end without hardware. This satisfies
SPECIFICATIONS.md §30.2 ("no notebook-only production logic") by giving deterministic,
versioned, reproducible synthetic fixtures instead of ad-hoc random tensors scattered
through tests.

Do NOT use this to make any accuracy or biomechanical claim — see README "Status".
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..data.schema import NodeGeometry

DEFAULT_NODE_GEOMETRY = [
    NodeGeometry("node-1", 0.0, 0.0, 1.2, 0.0, 0.0),
    NodeGeometry("node-2", 3.0, 0.0, 1.2, 90.0, 0.0),
    NodeGeometry("node-3", 3.0, 2.0, 1.2, 180.0, 0.0),
    NodeGeometry("node-4", 0.0, 2.0, 1.2, 270.0, 0.0),
]


def node_geometry_tensor(nodes: list[NodeGeometry] | None = None) -> torch.Tensor:
    nodes = nodes or DEFAULT_NODE_GEOMETRY
    return torch.tensor([n.as_tuple() for n in nodes], dtype=torch.float32)


def generate_synthetic_batch(
    batch_size: int = 4,
    time_steps: int = 128,
    num_nodes: int = 4,
    num_subcarriers: int = 56,
    sample_rate_hz: float = 20.0,
    cadence_spm_range: tuple[float, float] = (150.0, 190.0),
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Build a synthetic batch matching the §17.1 tensor contract.

    Simulates a periodic gait signature (one dominant frequency ~ cadence/60*2 Hz for
    left+right steps) riding on a slower breathing/torso-sway component, modulated per
    node by a simple line-of-sight attenuation factor from `DEFAULT_NODE_GEOMETRY`.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / sample_rate_hz
    t = np.arange(time_steps) * dt

    raw_iq = np.zeros((batch_size, time_steps, num_nodes, num_subcarriers, 2), dtype=np.float32)
    cadence_spm = np.zeros((batch_size, time_steps), dtype=np.float32)

    for b in range(batch_size):
        cadence = rng.uniform(*cadence_spm_range)
        step_freq_hz = cadence / 60.0  # steps per minute -> per second
        cadence_spm[b, :] = cadence

        subcarrier_phase = rng.uniform(0, 2 * math.pi, size=num_subcarriers)
        for n in range(num_nodes):
            node_atten = 0.6 + 0.4 * math.cos(math.radians(90.0 * n))
            gait_signal = np.sin(2 * math.pi * step_freq_hz * t + n * 0.3)
            sway = 0.2 * np.sin(2 * math.pi * 0.3 * t)
            amplitude = node_atten * (1.0 + 0.5 * gait_signal + sway)
            for s in range(num_subcarriers):
                phase = subcarrier_phase[s] + 0.1 * gait_signal
                noise_i = rng.normal(0, 0.02, size=time_steps)
                noise_q = rng.normal(0, 0.02, size=time_steps)
                raw_iq[b, :, n, s, 0] = amplitude * np.cos(phase) + noise_i
                raw_iq[b, :, n, s, 1] = amplitude * np.sin(phase) + noise_q

    node_mask = torch.ones(batch_size, time_steps, num_nodes, dtype=torch.bool)
    subcarrier_mask = torch.ones(batch_size, time_steps, num_nodes, num_subcarriers, dtype=torch.bool)
    treadmill = torch.zeros(batch_size, time_steps, 2, dtype=torch.float32)  # [speed_kmh, gradient_pct]
    treadmill[..., 0] = 10.0

    return {
        "raw_iq": torch.from_numpy(raw_iq),
        "node_mask": node_mask,
        "subcarrier_mask": subcarrier_mask,
        "node_geometry": node_geometry_tensor(),
        "treadmill": treadmill,
        "cadence_spm_target": torch.from_numpy(cadence_spm),
    }
