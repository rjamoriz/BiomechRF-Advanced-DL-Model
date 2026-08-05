"""Verifies the real-data pipeline (acquisition/session_loader.py +
training/dataset.py::RealCsiSessionDataset) end to end using on-disk JSONL fixtures --
no hardware required, but this exercises the exact file formats a real capture produces.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import yaml

from pytorch_advanced_mode.acquisition.session_loader import load_session
from pytorch_advanced_mode.models.biomech_rf_net import BiomechRfNet
from pytorch_advanced_mode.training.dataset import RealCsiSessionDataset

SAMPLE_RATE_HZ = 20.0
NUM_SUBCARRIERS = 8


def _write_node_jsonl(path, node_id: int, num_frames: int, start_ns: int, dt_ns: int, session_id: str):
    with path.open("w", encoding="utf-8") as f:
        for k in range(num_frames):
            t = k * 0.1
            i_vals = [int(20 * math.sin(2 * math.pi * 1.5 * t + s)) for s in range(NUM_SUBCARRIERS)]
            q_vals = [int(20 * math.cos(2 * math.pi * 1.5 * t + s)) for s in range(NUM_SUBCARRIERS)]
            frame = {
                "session_id": session_id,
                "host_received_ns": start_ns + k * dt_ns,
                "node_id": node_id,
                "sequence": k,
                "frequency_mhz": 2437,
                "rssi_dbm": -55,
                "noise_floor_dbm": -92,
                "antenna_count": 1,
                "subcarrier_count": NUM_SUBCARRIERS,
                "i": i_vals,
                "q": q_vals,
            }
            f.write(json.dumps(frame) + "\n")


@pytest.fixture
def session_dir(tmp_path):
    session_id = "TEST_SESSION_001"
    session_root = tmp_path / session_id
    session_root.mkdir()
    dt_ns = int(1e9 / SAMPLE_RATE_HZ)
    start_ns = 1_000_000_000

    for node_id in (1, 2, 3, 4):
        _write_node_jsonl(
            session_root / f"node_{node_id}.csi.jsonl",
            node_id=node_id,
            num_frames=200,
            start_ns=start_ns,
            dt_ns=dt_ns,
            session_id=session_id,
        )

    node_geometry = {
        "nodes": [
            {"node_id": 1, "x_m": 0.0, "y_m": 0.0, "z_m": 1.2, "yaw_deg": 0.0, "pitch_deg": 0.0},
            {"node_id": 2, "x_m": 3.0, "y_m": 0.0, "z_m": 1.2, "yaw_deg": 90.0, "pitch_deg": 0.0},
            {"node_id": 3, "x_m": 3.0, "y_m": 2.0, "z_m": 1.2, "yaw_deg": 180.0, "pitch_deg": 0.0},
            {"node_id": 4, "x_m": 0.0, "y_m": 2.0, "z_m": 1.2, "yaw_deg": 270.0, "pitch_deg": 0.0},
        ]
    }
    (tmp_path / "node_geometry.yaml").write_text(yaml.safe_dump(node_geometry))

    session_metadata = {"protocol": {"speed_kph": 10.0, "gradient_percent": 1.0}}
    (session_root / "session_metadata.yaml").write_text(yaml.safe_dump(session_metadata))

    return session_root


def test_load_session_shapes_and_masks(session_dir):
    session = load_session(session_dir, num_subcarriers=NUM_SUBCARRIERS, sample_rate_hz=SAMPLE_RATE_HZ)
    assert session.raw_iq.shape == (200, 4, NUM_SUBCARRIERS, 2)
    assert session.node_mask.shape == (200, 4)
    assert session.node_mask.all()  # all 4 nodes present at every timestep in this fixture
    assert session.subcarrier_mask.all()
    assert session.node_geometry.shape == (4, 6)
    assert np.allclose(session.treadmill[:, 0], 10.0)
    assert np.allclose(session.treadmill[:, 1], 1.0)


def test_load_session_marks_missing_node_frames_absent(session_dir):
    # Node 3's file: drop the middle third of frames entirely (simulates a dead node).
    node3_path = session_dir / "node_3.csi.jsonl"
    lines = node3_path.read_text().splitlines()
    kept = lines[:60] + lines[140:]
    node3_path.write_text("\n".join(kept) + "\n")

    session = load_session(session_dir, num_subcarriers=NUM_SUBCARRIERS, sample_rate_hz=SAMPLE_RATE_HZ)
    node3_col = session.node_ids.index(3)
    # Middle bins should now be marked absent for node 3 rather than interpolated.
    assert not session.node_mask[100, node3_col]
    assert session.node_mask[10, node3_col]
    assert session.node_mask[190, node3_col]
    # Other nodes are unaffected.
    node1_col = session.node_ids.index(1)
    assert session.node_mask[100, node1_col]


def test_real_dataset_produces_tensor_contract_windows(session_dir):
    dataset = RealCsiSessionDataset(
        session_dirs=[session_dir],
        window_size=32,
        window_stride=16,
        num_subcarriers=NUM_SUBCARRIERS,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    assert len(dataset) > 0
    item = dataset[0]
    assert item["raw_iq"].shape == (32, 4, NUM_SUBCARRIERS, 2)
    assert item["node_mask"].shape == (32, 4)
    assert item["subcarrier_mask"].shape == (32, 4, NUM_SUBCARRIERS)
    assert item["node_geometry"].shape == (4, 6)
    assert item["treadmill"].shape == (32, 2)


def test_real_dataset_feeds_biomech_rf_net(session_dir):
    dataset = RealCsiSessionDataset(
        session_dirs=[session_dir],
        window_size=32,
        window_stride=32,
        num_subcarriers=NUM_SUBCARRIERS,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    item = dataset[0]
    batch = {k: v.unsqueeze(0) for k, v in item.items()}  # add batch dim
    batch["node_geometry"] = item["node_geometry"]  # shared, no batch dim

    model = BiomechRfNet(num_subcarriers=NUM_SUBCARRIERS, embedding_dim=32, temporal_layers=1, temporal_heads=2)
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
    assert outputs["cadence_spm"].shape == (1, 32)
    assert torch.isfinite(outputs["cadence_spm"]).all()
