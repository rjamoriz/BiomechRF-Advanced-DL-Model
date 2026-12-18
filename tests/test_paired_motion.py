"""P1 contract tests: synthetic tensors and temporary derived-format fixtures only."""
import base64
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from pytorch_advanced_mode.models import paired_motion
from pytorch_advanced_mode.models.paired_motion import PairedMotionNet, load_window, synthetic_smoke
from pytorch_advanced_mode.models.paired_motion_trace import network_trace


def test_masked_values_and_short_islands_contribute_neither_features_nor_gradients():
    model = PairedMotionNet()
    nodes = torch.ones(1, 128, 4, dtype=torch.bool)
    nodes[:, 20:50] = False
    nodes[:, 30:38] = True  # too short for the nine-sample receptive field
    nodes[:, :, 2] = False
    carriers = torch.ones(1, 4, 192, dtype=torch.bool)
    carriers[:, :, ::3] = False
    carriers[:, 3] = False  # nominally present but no usable channels
    valid = nodes[..., None] & carriers[:, None]
    amplitude = torch.rand(1, 128, 4, 192)
    reference = model(amplitude, nodes, carriers)
    amplitude[~valid] = float("nan")
    amplitude[:, 30:38] = 1000.0
    actual = model(amplitude.requires_grad_(), nodes, carriers)
    for key, value in actual.items():
        torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
    sum(actual.values()).sum().backward()
    grad = amplitude.grad
    assert torch.isfinite(grad).all() and grad[valid].abs().sum() > 0
    assert not grad[~valid].any() and not grad[:, 30:38].any()
    assert not model.receiver_gate.grad[2:].any()
    assert not model.encoder[0].weight.grad[:, ::3].any()


def test_receiver_identity_matters_and_missing_receivers_are_excluded():
    model = PairedMotionNet()
    with torch.no_grad():
        model.receiver_gate[0].fill_(-4)
        model.receiver_gate[1].fill_(4)
    amplitude = torch.ones(3, 128, 4, 192)
    nodes = torch.zeros(3, 128, 4, dtype=torch.bool)
    nodes[0, :, 0] = True
    nodes[1, :, 1] = True
    nodes[2] = True
    carriers = torch.ones(3, 4, 192, dtype=torch.bool)
    carriers[2, 1:] = False
    outputs = model(amplitude, nodes, carriers)
    assert all(value.shape == (3,) for value in outputs.values())
    assert (outputs["step_hz"] >= 0).all() and (outputs["vertical_excursion"] >= 0).all()
    first, second, missing = torch.stack(list(outputs.values()), dim=1)
    assert not torch.allclose(first, second)
    torch.testing.assert_close(first, missing)


def test_no_bias_only_output_for_unusable_batch_member():
    amplitude = torch.rand(2, 128, 4, 192)
    nodes = torch.ones(2, 128, 4, dtype=torch.bool)
    carriers = torch.ones(2, 4, 192, dtype=torch.bool)
    carriers[1] = False
    with pytest.raises(ValueError, match="consecutive valid"):
        PairedMotionNet()(amplitude, nodes, carriers)


@pytest.fixture
def arrays():
    return {
        "amplitude": np.broadcast_to(np.arange(144, dtype=np.float32)[:, None, None], (144, 4, 192)).copy(),
        "node_mask": np.ones((144, 4), dtype=bool),
        "subcarrier_mask": np.ones((4, 192), dtype=bool),
        "times_s": np.arange(144, dtype=np.float64) / 16,
        "window_starts": np.array([0, 16], dtype=np.int64),
    }


def test_indexed_npz_loads_only_csi_and_masks(tmp_path, arrays):
    path = tmp_path / "derived.npz"
    arrays["node_mask"][16, 0] = False
    arrays["amplitude"][16, 0] = np.nan
    arrays["subcarrier_mask"][1, 5] = False
    arrays["amplitude"][:, 1, 5] = np.inf
    # Object arrays would raise with allow_pickle=False if the loader touched targets.
    extra = np.array([None], dtype=object)
    np.savez_compressed(path, **arrays, camera=extra, targets=extra, target_mask=extra)
    batch = load_window(path, 1)
    assert set(batch) == {"amplitude", "node_mask", "subcarrier_mask"}
    assert batch["amplitude"].shape == (1, 128, 4, 192)
    assert batch["amplitude"].dtype == torch.float32
    assert not batch["amplitude"][0, 0, 0].any()
    assert not batch["amplitude"][0, :, 1, 5].any()
    torch.testing.assert_close(batch["amplitude"][0, :, 3, 0], torch.arange(16, 144).float())
    assert torch.equal(batch["node_mask"][0], torch.from_numpy(arrays["node_mask"][16:]))
    assert torch.equal(batch["subcarrier_mask"][0], torch.from_numpy(arrays["subcarrier_mask"]))
    assert all(v.shape == (1,) for v in PairedMotionNet()(**batch).values())
    for index in (-1, 2):
        with pytest.raises(IndexError):
            load_window(path, index)


@pytest.mark.parametrize(("key", "bad"), [
    ("amplitude", lambda a: a.astype(np.float64)),
    ("amplitude", lambda a: a[:, :, :-1]),
    ("amplitude", lambda a: np.full_like(a, np.nan)),
    ("node_mask", lambda a: a.astype(np.uint8)),
    ("node_mask", lambda a: a[:-1]),
    ("subcarrier_mask", lambda a: a[:, :-1]),
    ("subcarrier_mask", lambda a: a.astype(np.int32)),
    ("times_s", lambda a: a.astype(np.float32)),
    ("times_s", lambda a: a * 2),
    ("times_s", lambda a: a + 1_700_000_000),
    ("times_s", lambda a: np.full_like(a, np.nan)),
    ("window_starts", lambda a: a.astype(np.int32)),
    ("window_starts", lambda a: a - 1),
    ("window_starts", lambda a: a + 1),
])
def test_npz_rejects_invalid_contract(tmp_path, arrays, key, bad):
    arrays[key] = bad(arrays[key])
    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=key):
        load_window(path)


def test_missing_mask_never_defaults_to_all_valid(tmp_path, arrays):
    del arrays["node_mask"]
    path = tmp_path / "missing.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="node_mask"):
        load_window(path)


def test_optional_node_ids_must_match_receiver_gates(tmp_path, arrays):
    path = tmp_path / "reordered.npz"
    np.savez(path, **arrays, node_ids=[2, 1, 3, 4])
    with pytest.raises(ValueError, match="node_ids"):
        load_window(path)


def test_dashboard_cli_synthetic_backward_and_json_only():
    result = subprocess.run(
        [sys.executable, "-m", "pytorch_advanced_mode.models.paired_motion"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    report = json.loads(result.stdout)
    assert set(report) == {"status", "parameters", "architecture", "outputs", "torch_version"}
    assert report["status"] == "PASS" and report["torch_version"] == str(torch.__version__)
    assert report["parameters"] == sum(p.numel() for p in PairedMotionNet().parameters())
    assert isinstance(report["architecture"], str) and report["architecture"]
    assert report["outputs"] == ["runner_logit", "step_hz", "vertical_excursion", "trunk_deg"]


def test_smoke_fails_on_disconnected_parameter(monkeypatch):
    original = PairedMotionNet.__init__

    def disconnected(self):
        original(self)
        self.unused = torch.nn.Parameter(torch.ones(1))

    monkeypatch.setattr(PairedMotionNet, "__init__", disconnected)
    with pytest.raises(RuntimeError, match="gradient: unused"):
        synthetic_smoke()


def _decoded(item):
    values = np.frombuffer(base64.b64decode(item["data"]), np.uint8)
    assert values.size == item["rows"] * item["cols"]
    return values.reshape(item["rows"], item["cols"])


def test_network_trace_cli_maps_follow_masks():
    result = subprocess.run(
        [sys.executable, "-m", "pytorch_advanced_mode.models.paired_motion_trace"],
        capture_output=True, text=True, check=True, timeout=90,
    )
    report = json.loads(result.stdout)
    trace = report.pop("trace")
    assert report == synthetic_smoke()
    assert trace["synthetic"] is True and all(check["pass"] for check in trace["checks"])
    assert sum(layer["params"] for layer in trace["layers"]) == report["parameters"]
    first, last = trace["dropout_frames"]
    gap = slice(first, last + 1)
    a, b = trace["scenarios"]
    conv3 = _decoded(a["receivers"][1]["conv3"])
    touched = np.arange(conv3.shape[1])
    touched = (touched + trace["receptive_field"] - 1 >= first) & (touched <= last)
    assert (conv3[:, touched] == 255).all() and (conv3[:, ~touched] != 255).all()
    assert len(a["receivers"][1]["conv3"]["row_min"]) == conv3.shape[0]
    assert (conv3[:, ~touched].min(1) == 0).all() and (conv3[:, ~touched].max(1) == 254).all()
    assert (_decoded(a["receivers"][1]["influence"])[:, gap] % 255 == 0).all()
    assert (_decoded(a["receivers"][1]["influence"])[:, :first] % 255 != 0).any()
    assert (_decoded(b["receivers"][0]["stem"]) == 255).all() and b["share"][0] == 0.0
    assert (_decoded(b["pooled"])[0] == 255).all() and not b["active"][0]


def test_network_trace_fails_when_masked_spans_leak(monkeypatch):
    original = paired_motion._prepare

    def leaky(*args):
        clean, spans = original(*args)
        return clean, torch.ones_like(spans)

    monkeypatch.setattr(paired_motion, "_prepare", leaky)
    with pytest.raises(RuntimeError, match="Dropout frames have no influence.*offline receiver"):
        network_trace()
