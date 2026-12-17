"""Synthetic forward/backward trace of PairedMotionNet for the dashboard network inspector.

Generated inputs only: no recordings, optimizer, training or predictions. The maps show how the
computation treats valid and masked data, not what the untrained weights mean.
"""
from __future__ import annotations

import base64
import json
import math

import numpy as np
import torch
from torch import Tensor

from .paired_motion import (CARRIERS, KERNEL, NODES, OUTPUTS, RATE_HZ, RECEPTIVE_FIELD, WINDOW,
                            PairedMotionNet, _prepare, synthetic_smoke)

SEED = 17  # same initialization as synthetic_smoke()
STEP_HZ = 2.9  # generated modulation (~174 steps/min), not a measurement
GROUP = 4  # subcarriers averaged per heatmap row
DROPOUT = slice(40, 56)  # 1 s gap on receiver 2 in scenario A
# Inactive columns of the 192-subcarrier frame format, identical on all four receivers in recordings.
NULL_CARRIERS = (0, *range(27, 38), *range(93, 100), *range(157, 164))
SCENARIOS = ("Four receivers · 1 s dropout on receiver 2", "Receiver 1 offline")
STAGES = (("stem", 1, 1), ("conv2", 3, KERNEL), ("conv3", 5, RECEPTIVE_FIELD))
EXCLUDED = 255


def synthetic_batch(generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """Two generated windows sharing one periodic signal; NaN marks every masked sample."""
    t = torch.arange(WINDOW, dtype=torch.float32)[:, None] / RATE_HZ
    k = torch.arange(CARRIERS, dtype=torch.float32)
    amplitude = torch.empty(WINDOW, NODES, CARRIERS)
    for n, depth in enumerate((0.9, 1.4, 1.1, 0.6)):
        profile = 12 + 4 * torch.sin(2 * math.pi * k / 70 + n)
        phase = 2 * math.pi * k / 55 + 1.3 * n
        motion = torch.sin(2 * math.pi * STEP_HZ * t + phase) + 0.4 * torch.sin(math.pi * STEP_HZ * t + phase / 2)
        amplitude[:, n] = profile + depth * motion
    amplitude += 0.25 * torch.randn(amplitude.shape, generator=generator)
    amplitude = amplitude.expand(2, -1, -1, -1).clone()
    nodes = torch.ones(2, WINDOW, NODES, dtype=torch.bool)
    nodes[0, DROPOUT, 1] = False
    nodes[1, :, 0] = False
    carriers = torch.ones(2, NODES, CARRIERS, dtype=torch.bool)
    carriers[:, :, list(NULL_CARRIERS)] = False
    amplitude[~(nodes[..., None] & carriers[:, None])] = float("nan")
    return amplitude, nodes, carriers


def _scaled(maps: list[tuple[np.ndarray, np.ndarray]], *, lo: float | None = None, hi: float | None = None,
            sqrt: bool = False, rows: bool = False, **meta) -> list[dict]:
    """Quantize maps: 0–254 spans min…max (per row if rows=True), 255 marks excluded cells.

    min/max always hold the range shared by every map in the call, so a viewer can draw rows on
    their own contrast (temporal structure) or on one shared scale (magnitude) without 8-bit banding.
    """
    shown = np.concatenate([v[~x] for v, x in maps]) if maps else np.zeros(0)
    lo = float(shown.min()) if lo is None and shown.size else lo or 0.0
    hi = float(shown.max()) if hi is None and shown.size else hi or 0.0
    f = np.sqrt if sqrt else (lambda v: v)
    out = []
    for values, excluded in maps:
        if rows:
            masked = np.ma.masked_array(values, excluded)
            low = np.asarray(masked.min(1).filled(0.0), float)[:, None]
            high = np.asarray(masked.max(1).filled(0.0), float)[:, None]
        else:
            low, high = np.full((len(values), 1), lo), np.full((len(values), 1), hi)
        span = f(high) - f(low)
        span[span == 0] = 1.0
        q = np.clip(np.rint(254 * (f(np.clip(values, low, high)) - f(low)) / span), 0, 254).astype(np.uint8)
        q[excluded] = EXCLUDED
        item = {"rows": int(q.shape[0]), "cols": int(q.shape[1]), "min": lo, "max": hi,
                "data": base64.b64encode(q.tobytes()).decode("ascii"), **({"scale": "sqrt"} if sqrt else {}), **meta}
        if rows:
            item["row_min"] = [float(f"{v:.6g}") for v in low[:, 0]]
            item["row_max"] = [float(f"{v:.6g}") for v in high[:, 0]]
        out.append(item)
    return out


def _grouped(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[T,C] → mean over valid subcarriers per group, as [C/GROUP, T] plus fully-masked cells."""
    total = np.where(mask, values, 0.0).reshape(WINDOW, CARRIERS // GROUP, GROUP).sum(-1)
    count = mask.reshape(WINDOW, CARRIERS // GROUP, GROUP).sum(-1)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return mean.T, (count == 0).T


def network_trace() -> dict[str, object]:
    """Run synthetic_smoke(), then trace one forward/backward pass and verify mask isolation."""
    summary = synthetic_smoke()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = PairedMotionNet()
    amplitude, nodes, carriers = synthetic_batch(torch.Generator().manual_seed(SEED))
    captured: dict[str, Tensor] = {}

    def keep(name: str):
        def hook(_module, _inputs, output):
            captured[name] = output
        return hook

    def keep_input(name: str):
        def hook(_module, inputs):
            captured[name] = inputs[0]
        return hook

    handles = [model.encoder[index].register_forward_hook(keep(name)) for name, index, _ in STAGES]
    handles += [model.encoder.register_forward_pre_hook(keep_input("signals")),
                model.head.register_forward_pre_hook(keep_input("fused"))]
    amplitude.requires_grad_()
    try:
        outputs = model(amplitude, nodes, carriers)
    finally:
        for handle in handles:
            handle.remove()

    # Same dummy objective as synthetic_smoke(); there is no optimizer step. The influence map uses the
    # gradient on the zero-filled tensor the convolutions see, so a dark gap shows span isolation, not masked_fill.
    objective = torch.stack(list(outputs.values())).square().mean()
    (d_clean,) = torch.autograd.grad(objective, (captured["signals"],), retain_graph=True)
    objective.backward()

    batch = len(amplitude)
    valid = nodes[..., None] & carriers[:, None]
    frames = nodes & carriers.any(-1)[:, None, :]
    spans = _prepare(amplitude.detach(), nodes, carriers)[1]
    support = spans.transpose(1, 2).unsqueeze(2)
    conv3 = captured["conv3"].detach().unflatten(0, (batch, NODES))
    pooled = conv3.masked_fill(~support, 0.0).sum(-1) / support.sum(-1).clamp_min(1)
    active = spans.any(dim=1)
    gate = model.receiver_gate.detach().sigmoid()
    weighted = pooled * gate
    fused = weighted.sum(1) / active.sum(1, keepdim=True)
    share = weighted.abs().sum(-1)
    share = share / share.sum(-1, keepdim=True)

    d_clean = d_clean.unflatten(0, (batch, NODES))
    gap = float(d_clean[0, 1, :, DROPOUT].abs().max())
    kept = float(d_clean[0, 1].abs().amax(0)[frames[0, :, 1]].max())
    offline = float(d_clean[1, 0].abs().max())
    probe = amplitude.detach().clone()
    probe[1, :, 0] = 1000 * torch.rand(WINDOW, CARRIERS, generator=torch.Generator().manual_seed(SEED + 1))
    with torch.no_grad():
        moved = model(probe, nodes, carriers)
    unchanged = all(torch.equal(moved[key][1], outputs[key][1].detach()) for key in OUTPUTS)
    grads = [(name, p) for name, p in model.named_parameters()]
    reached = [name for name, p in grads if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.any()]
    values = torch.stack([outputs[key].detach() for key in OUTPUTS])
    checks = [
        {"id": "finite", "label": "Finite outputs for both scenarios", "pass": bool(torch.isfinite(values).all()),
         "detail": f"{int(torch.isfinite(values).sum())} of {values.numel()} values; NaN inputs at masked samples"},
        {"id": "gradient", "label": "Backward pass reaches every parameter tensor", "pass": len(reached) == len(grads),
         "detail": f"{len(reached)} of {len(grads)} tensors with a finite, nonzero gradient"},
        {"id": "dropout", "label": "Dropout frames have no influence", "pass": gap == 0.0 and kept > 0.0,
         "detail": f"max |∂L/∂x| {gap:.1e} inside the gap vs {kept:.1e} on valid frames of receiver 2"},
        {"id": "offline", "label": "An offline receiver cannot change outputs", "pass": unchanged and offline == 0.0,
         "detail": f"max |∂L/∂x| {offline:.1e} on receiver 1 in scenario B; outputs identical after replacing its "
                   "data with random values"},
        {"id": "mirror", "label": "Inspector reproduces the model's fusion",
         "pass": bool(torch.allclose(fused, captured["fused"].detach(), rtol=0, atol=1e-6)),
         "detail": "recomputed gated mean equals the input of the linear heads"},
    ]
    failed = [c["label"] for c in checks if not c["pass"]]
    if failed:
        raise RuntimeError("network trace failed: " + "; ".join(failed))

    enc = model.encoder
    count = lambda module: sum(p.numel() for p in module.parameters())  # noqa: E731
    stem_shape = list(captured["stem"].shape[1:])
    layers = [
        {"id": "input", "label": "CSI amplitude", "shape": [WINDOW, NODES, CARRIERS], "params": 0,
         "detail": f"{WINDOW / RATE_HZ:g} s at {RATE_HZ} Hz · {NODES} receivers · {CARRIERS} subcarriers"},
        {"id": "mask", "label": "Mask · log ratio", "shape": [WINDOW, NODES, CARRIERS], "params": 0,
         "detail": "log(1+a) minus each subcarrier's window mean over supported frames; missing, "
                   "null and unsupported → 0"},
        {"id": "stem", "label": "1×1 conv · SiLU", "shape": stem_shape, "params": count(enc[0]),
         "detail": f"{CARRIERS} subcarriers → {stem_shape[0]} channels, shared by receivers"},
        {"id": "conv2", "label": f"Conv k={KERNEL} · SiLU", "shape": list(captured["conv2"].shape[1:]),
         "params": count(enc[2]), "detail": f"{KERNEL} frames ≈ {KERNEL / RATE_HZ:.2f} s"},
        {"id": "conv3", "label": f"Conv k={KERNEL} · SiLU", "shape": list(captured["conv3"].shape[1:]),
         "params": count(enc[4]), "detail": f"receptive field {RECEPTIVE_FIELD} frames ≈ {RECEPTIVE_FIELD / RATE_HZ:.2f} s"},
        {"id": "pool", "label": "Masked time mean", "shape": list(pooled.shape[1:]), "params": 0,
         "detail": f"only fully valid {RECEPTIVE_FIELD}-frame spans"},
        {"id": "fuse", "label": "Receiver gates · mean", "shape": list(fused.shape[1:]),
         "params": model.receiver_gate.numel(), "detail": "σ(gate) per receiver, averaged over active receivers"},
        {"id": "head", "label": "Linear heads", "shape": [len(OUTPUTS)], "params": count(model.head),
         "detail": ", ".join(OUTPUTS)},
    ]
    if sum(layer["params"] for layer in layers) != summary["parameters"]:
        raise RuntimeError("layer parameter counts do not add up")

    a, m = amplitude.detach().numpy(), valid.numpy()
    g = d_clean.abs().transpose(2, 3).numpy()
    c = carriers.numpy()
    every = [(b, n) for b in range(batch) for n in range(NODES)]
    receivers = {(b, n): {} for b, n in every}
    inputs = [_grouped(a[b, :, n], m[b, :, n]) for b, n in every]
    influence = [_grouped(g[b, n], np.broadcast_to(c[b, n], (WINDOW, CARRIERS))) for b, n in every]
    for key, maps in (("input", _scaled(inputs, rows=True, frames=1, unit="a.u.")),
                      ("influence", _scaled(influence, lo=0.0, sqrt=True, rows=True, frames=1))):
        for where, item in zip(every, maps):
            receivers[where][key] = item
    for name, _, width in STAGES:
        feats = captured[name].detach().unflatten(0, (batch, NODES)).numpy()
        ok = frames.unfold(1, width, 1).all(-1).numpy()
        for where, item in zip(every, _scaled([(feats[b, n], ~np.broadcast_to(ok[b, :, n], feats[b, n].shape))
                                               for b, n in every], rows=True, frames=width)):
            receivers[where][name] = item
    inactive = ~active.numpy()
    pooled_maps = _scaled([(pooled[b].numpy(), np.broadcast_to(inactive[b, :, None], pooled[b].shape))
                           for b in range(batch)])
    fused_maps = _scaled([(fused[b : b + 1].numpy(), np.zeros((1, fused.shape[1]), bool)) for b in range(batch)])
    weights = enc[0].weight.detach()[..., 0].numpy()
    limit = float(np.abs(weights).max())
    null = np.zeros(weights.shape, bool)
    null[:, list(NULL_CARRIERS)] = True

    return {**summary, "trace": {
        "synthetic": True, "seed": SEED, "step_hz": STEP_HZ, "rate_hz": RATE_HZ, "window": WINDOW,
        "receptive_field": RECEPTIVE_FIELD, "carrier_group": GROUP, "null_carriers": list(NULL_CARRIERS),
        "dropout_frames": [DROPOUT.start, DROPOUT.stop - 1],
        "encoding": "base64 uint8 row-major; 0–254 span min…max (sqrt if scale=sqrt); 255 = excluded",
        "layers": layers, "checks": checks,
        "gradients": [{"name": name, "shape": list(p.shape), "parameters": p.numel(),
                       "grad_norm": float(p.grad.norm()), "weight_norm": float(p.detach().norm())} for name, p in grads],
        "gate": _scaled([(gate.numpy(), np.zeros(gate.shape, bool))], lo=0.0, hi=1.0)[0],
        "stem_weights": _scaled([(weights, null)], lo=-limit, hi=limit, palette="div")[0],
        "scenarios": [{
            "id": "AB"[b], "label": SCENARIOS[b], "active": active[b].tolist(),
            "outputs": {key: float(outputs[key][b]) for key in OUTPUTS},
            "share": [float(v) for v in share[b]],
            "pooled": pooled_maps[b], "fused": fused_maps[b],
            "receivers": [receivers[(b, n)] for n in range(NODES)],
        } for b in range(batch)],
    }}


if __name__ == "__main__":
    print(json.dumps(network_trace(), allow_nan=False))
