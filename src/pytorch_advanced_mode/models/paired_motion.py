"""P1 amplitude-only research model. The module CLI runs a synthetic check only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from numpy.lib.npyio import NpzFile
from torch import Tensor, nn
from torch.nn import functional as F


WINDOW, RATE_HZ = 128, 16
NODES, CARRIERS = 4, 192
KERNEL = 5
RECEPTIVE_FIELD = 1 + 2 * (KERNEL - 1)
OUTPUTS = ("runner_logit", "step_hz", "vertical_excursion", "trunk_deg")


def _prepare(amplitude: Tensor, node_mask: Tensor, subcarrier_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Sanitize a batch and locate CNN outputs supported entirely by observations."""
    if amplitude.ndim != 4 or amplitude.shape[1:] != (WINDOW, NODES, CARRIERS) or not len(amplitude):
        raise ValueError("amplitude must have shape [B,128,4,192] with B > 0")
    if amplitude.dtype != torch.float32:
        raise ValueError("amplitude must be float32")
    if node_mask.shape != amplitude.shape[:3] or node_mask.dtype != torch.bool:
        raise ValueError("node_mask must be bool [B,128,4]")
    carrier_shape = (len(amplitude), NODES, CARRIERS)
    if subcarrier_mask.shape != carrier_shape or subcarrier_mask.dtype != torch.bool:
        raise ValueError("subcarrier_mask must be bool [B,4,192]")

    # A receiver without carriers cannot supply even a nominally present frame.
    frames = node_mask & subcarrier_mask.any(dim=-1)[:, None, :]
    spans = frames.unfold(1, RECEPTIVE_FIELD, 1).all(dim=-1)
    if not spans.flatten(1).any(dim=1).all():
        raise ValueError(f"each window needs {RECEPTIVE_FIELD} consecutive valid frames on a receiver")

    # Multiplication by zero would propagate NaNs from missing samples.
    valid = node_mask[..., None] & subcarrier_mask[:, None]
    clean = amplitude.masked_fill(~valid, 0.0)
    if not torch.isfinite(clean).all():
        raise ValueError("non-finite amplitude at a valid sample")
    if (clean < 0).any():
        raise ValueError("negative amplitude at a valid sample")
    return clean, spans


def _log_ratio(clean: Tensor, node_mask: Tensor, subcarrier_mask: Tensor, spans: Tensor) -> Tensor:
    """log(1+a) minus each subcarrier's mean over this window's supported frames; 0 elsewhere.

    Supported frames lie inside at least one complete receptive field, so short islands still have
    no influence. Removing the static per-carrier level (room and link geometry) uses only the
    window itself, so no statistic crosses windows, sessions or data splits.
    """
    edge = spans.new_zeros(len(spans), RECEPTIVE_FIELD - 1, NODES)
    supported = torch.cat((edge, spans, edge), 1).unfold(1, RECEPTIVE_FIELD, 1).any(-1)
    used = (node_mask & supported)[..., None] & subcarrier_mask[:, None]
    logs = torch.log1p(clean).masked_fill(~used, 0.0)
    mean = logs.sum(1, keepdim=True) / used.sum(1, keepdim=True).clamp_min(1)
    return (logs - mean).masked_fill(~used, 0.0)


def _csi_arrays(data: NpzFile) -> tuple[np.ndarray, ...]:
    """Validate the CSI part of a P1 archive; return times, starts, amplitude, node and carrier masks."""
    required = {"amplitude", "node_mask", "subcarrier_mask", "window_starts", "times_s"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"missing NPZ keys: {sorted(missing)}")
    if "node_ids" in data.files and not np.array_equal(data["node_ids"], (1, 2, 3, 4)):
        raise ValueError("node_ids must be in receiver order 1, 2, 3, 4")
    times = data["times_s"]
    if times.ndim != 1 or times.dtype != np.float64 or not np.isfinite(times).all():
        raise ValueError("times_s must be finite float64 [T]")
    if not np.allclose(times, np.arange(len(times)) / RATE_HZ, rtol=0, atol=1e-8):
        raise ValueError("times_s must be a relative 16 Hz grid beginning at zero")
    starts = data["window_starts"]
    if starts.ndim != 1 or starts.dtype != np.int64:
        raise ValueError("window_starts must be int64 [W]")
    if (starts < 0).any() or (starts > len(times) - WINDOW).any():
        raise ValueError("window_starts contains an out-of-bounds window")
    amplitude = data["amplitude"]
    nodes = data["node_mask"]
    carriers = data["subcarrier_mask"]
    if amplitude.shape != (len(times), NODES, CARRIERS) or amplitude.dtype != np.float32:
        raise ValueError("amplitude must be float32 [T,4,192]")
    if nodes.shape != (len(times), NODES) or nodes.dtype != np.bool_:
        raise ValueError("node_mask must be bool [T,4]")
    if carriers.shape != (NODES, CARRIERS) or carriers.dtype != np.bool_:
        raise ValueError("subcarrier_mask must be bool [4,192]")
    return times, starts, amplitude, nodes, carriers


def load_window(path: str | Path, window_index: int = 0) -> dict[str, Tensor]:
    """Read one indexed P1 window as a batch of one. Never deserialize labels."""
    if isinstance(window_index, bool) or not isinstance(window_index, (int, np.integer)):
        raise TypeError("window_index must be an integer")
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, NpzFile):
        raise ValueError("expected an NPZ archive")
    with archive as data:
        _, starts, amplitude, nodes, carriers = _csi_arrays(data)
        if not 0 <= window_index < len(starts):
            raise IndexError("window_index outside window_starts")
        start = int(starts[window_index])
        selected = slice(start, start + WINDOW)
        # Copy just the selected rows so returned tensors don't retain the whole session.
        batch = {
            "amplitude": torch.from_numpy(amplitude[selected].copy()).unsqueeze(0),
            "node_mask": torch.from_numpy(nodes[selected].copy()).unsqueeze(0),
            "subcarrier_mask": torch.from_numpy(carriers).unsqueeze(0),
        }
    batch["amplitude"], _ = _prepare(**batch)
    return batch


class PairedMotionNet(nn.Module):
    """Shared per-receiver temporal CNN with identity-gated, masked mean fusion."""

    def __init__(self) -> None:
        super().__init__()
        width = 24
        self.encoder = nn.Sequential(
            nn.Conv1d(CARRIERS, width, 1, bias=False),
            nn.SiLU(),
            nn.Conv1d(width, width, KERNEL),
            nn.SiLU(),
            nn.Conv1d(width, width, KERNEL),
            nn.SiLU(),
        )
        self.receiver_gate = nn.Parameter(torch.empty(NODES, width))
        nn.init.normal_(self.receiver_gate, std=0.2)
        self.head = nn.Linear(width, len(OUTPUTS))

    def forward(self, amplitude: Tensor, node_mask: Tensor, subcarrier_mask: Tensor) -> dict[str, Tensor]:
        """Consume only CSI [B,128,4,192] and its two boolean masks; return [B] per head."""
        clean, spans = _prepare(amplitude, node_mask, subcarrier_mask)
        normalized = _log_ratio(clean, node_mask, subcarrier_mask, spans)
        signals = normalized.permute(0, 2, 3, 1).flatten(0, 1)
        features = self.encoder(signals).unflatten(0, (len(clean), NODES))

        # No batch statistics or padding: invalid spans cannot affect valid ones.
        support = spans.transpose(1, 2).unsqueeze(2)
        nodes = features.masked_fill(~support, 0.0).sum(-1) / support.sum(-1).clamp_min(1)
        # Multiplicative identity, not an additive embedding for absent receivers.
        active = spans.any(dim=1)
        fused = (nodes * self.receiver_gate.sigmoid()).sum(1) / active.sum(1, keepdim=True)
        runner, step, hip, trunk = self.head(fused).unbind(dim=-1)
        return {
            "runner_logit": runner,
            "step_hz": F.softplus(step),
            "vertical_excursion": F.softplus(hip),
            "trunk_deg": trunk,
        }


def synthetic_smoke() -> dict[str, object]:
    """Check all heads and the backward path on CPU, without an optimizer or data files."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        model = PairedMotionNet()
        amplitude = torch.rand(2, WINDOW, NODES, CARRIERS)
        nodes = torch.ones(2, WINDOW, NODES, dtype=torch.bool)
        carriers = torch.ones(2, NODES, CARRIERS, dtype=torch.bool)
        nodes[0, 32:48, :] = False
        carriers[1, 0] = False
        amplitude[~nodes] = float("nan")
        outputs = model(amplitude, nodes, carriers)
        if tuple(outputs) != OUTPUTS or any(
            value.shape != (2,) or not torch.isfinite(value).all() for value in outputs.values()
        ):
            raise RuntimeError("invalid synthetic outputs")
        torch.stack(list(outputs.values())).square().mean().backward()
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if grad is None or not torch.isfinite(grad).all() or not grad.any():
                raise RuntimeError(f"missing, non-finite or zero gradient: {name}")
        return {
            "status": "PASS",
            "parameters": sum(p.numel() for p in model.parameters()),
            "architecture": "PairedMotionNet: shared temporal CNN + masked receiver-gated mean",
            "outputs": list(outputs),
            "torch_version": str(torch.__version__),
        }


if __name__ == "__main__":
    print(json.dumps(synthetic_smoke(), allow_nan=False))
