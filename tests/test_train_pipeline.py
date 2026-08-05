"""End-to-end tests for the extended training/train.py: contrastive pretraining,
checkpoint save/load, and supervised training on the real-data pipeline (including
paired keypoints labels feeding the pose + joint_angles losses)."""
from __future__ import annotations

import json
import math

import torch
import yaml

from pytorch_advanced_mode.models.kinematics import KEYPOINT_INDEX
from pytorch_advanced_mode.training import train as train_module

SAMPLE_RATE_HZ = 20.0
NUM_SUBCARRIERS = 8


def _write_small_config(tmp_path) -> "Path":
    config = {
        "data": {
            "num_nodes": 4,
            "num_subcarriers": NUM_SUBCARRIERS,
            "iq_channels": 2,
            "window_size": 16,
            "window_stride": 16,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "num_keypoints": 17,
            "asymmetry_feature_dim": 8,
        },
        "model": {
            "embedding_dim": 16,
            "encoder": {"conv_channels": [8, 16], "kernel_size": 5, "dropout": 0.1},
            "cross_node_attention": {"num_heads": 2, "dropout": 0.1},
            "temporal_backbone": {
                "type": "transformer", "num_layers": 1, "num_heads": 2, "ff_dim": 32,
                "dropout": 0.1, "max_len": 64,
            },
            "heads": {"hidden_dim": 16},
        },
        "training": {"batch_size": 2, "learning_rate": 1e-3, "weight_decay": 1e-4},
    }
    path = tmp_path / "small_model.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_transfer_pretrain_runs_on_synthetic_and_saves_checkpoint(tmp_path):
    config_path = _write_small_config(tmp_path)
    checkpoint_path = tmp_path / "pretrained.pt"

    model = train_module.train(
        stage="transfer_pretrain",
        epochs=1,
        config_path=config_path,
        data_source="synthetic",
        save_checkpoint_path=checkpoint_path,
    )
    assert checkpoint_path.exists()

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["stage"] == "transfer_pretrain"
    assert "encoder.amplitude_branch.0.weight" in checkpoint["model_state_dict"]
    assert isinstance(model, torch.nn.Module)


def test_load_checkpoint_transfers_encoder_weights(tmp_path):
    config_path = _write_small_config(tmp_path)
    checkpoint_path = tmp_path / "pretrained.pt"

    pretrained_model = train_module.train(
        stage="transfer_pretrain", epochs=1, config_path=config_path,
        data_source="synthetic", save_checkpoint_path=checkpoint_path,
    )

    config = train_module.load_config(config_path)
    fresh_model = train_module.build_model(config)
    fresh_encoder_weight = fresh_model.encoder.amplitude_branch[0].weight.clone()

    train_module.load_checkpoint(fresh_model, checkpoint_path)
    loaded_weight = fresh_model.encoder.amplitude_branch[0].weight
    pretrained_weight = pretrained_model.encoder.amplitude_branch[0].weight

    assert torch.allclose(loaded_weight, pretrained_weight)
    assert not torch.allclose(loaded_weight, fresh_encoder_weight)  # actually changed


def test_supervised_stage_runs_on_synthetic_cadence(tmp_path):
    config_path = _write_small_config(tmp_path)
    train_module.train(stage="cadence", epochs=1, config_path=config_path, data_source="synthetic")
    # No assertion beyond "it didn't raise" -- the shape/finiteness contract is already
    # covered by tests/test_model_shapes.py; this test is about the CLI plumbing.


def _write_real_session_with_keypoints(tmp_path):
    session_id = "TEST_KP_SESSION"
    session_root = tmp_path / session_id
    session_root.mkdir()
    dt_ns = int(1e9 / SAMPLE_RATE_HZ)
    start_ns = 1_000_000_000
    num_frames = 64

    for node_id in (1, 2, 3, 4):
        with (session_root / f"node_{node_id}.csi.jsonl").open("w") as f:
            for k in range(num_frames):
                t = k * (1.0 / SAMPLE_RATE_HZ)
                i_vals = [int(10 * math.sin(2 * math.pi * 1.5 * t + s)) for s in range(NUM_SUBCARRIERS)]
                q_vals = [int(10 * math.cos(2 * math.pi * 1.5 * t + s)) for s in range(NUM_SUBCARRIERS)]
                f.write(json.dumps({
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
                }) + "\n")

    node_geometry = {
        "nodes": [
            {"node_id": n, "x_m": float(n), "y_m": 0.0, "z_m": 1.2, "yaw_deg": 0.0, "pitch_deg": 0.0}
            for n in (1, 2, 3, 4)
        ]
    }
    (tmp_path / "node_geometry.yaml").write_text(yaml.safe_dump(node_geometry))

    # Synthetic-but-plausible paired keypoints: a fixed rest pose (real usage would come
    # from a synced camera/mocap reference system per §2.2).
    with (session_root / "keypoints.jsonl").open("w") as f:
        for k in range(num_frames):
            keypoints = [[0.0, 0.0, 1.0]] * 17
            keypoints[KEYPOINT_INDEX["left_hip"]] = [0.1, 0.0, 0.9]
            keypoints[KEYPOINT_INDEX["right_hip"]] = [-0.1, 0.0, 0.9]
            keypoints[KEYPOINT_INDEX["left_knee"]] = [0.1, 0.0, 0.5]
            keypoints[KEYPOINT_INDEX["right_knee"]] = [-0.1, 0.0, 0.5]
            keypoints[KEYPOINT_INDEX["left_ankle"]] = [0.1, 0.0, 0.0]
            keypoints[KEYPOINT_INDEX["right_ankle"]] = [-0.1, 0.0, 0.0]
            f.write(json.dumps({
                "host_received_ns": start_ns + k * dt_ns,
                "keypoints": keypoints,
            }) + "\n")

    return session_root


def test_supervised_keypoints_stage_runs_on_real_data_with_labels(tmp_path):
    config_path = _write_small_config(tmp_path)
    session_dir = _write_real_session_with_keypoints(tmp_path)

    # Should not raise: real data with paired keypoints.jsonl provides "pose" and
    # "joint_angles" targets, matching the "keypoints" stage's active loss terms.
    train_module.train(
        stage="keypoints",
        epochs=1,
        config_path=config_path,
        data_source="real",
        sessions_dir=[session_dir],
    )


def test_compute_losses_raises_when_truly_no_signal_available():
    """Direct unit test of the guard in `total_loss`/`train_supervised_stage`: if a stage
    is configured with zero active loss terms (not a realistic `STAGE_LOSS_KEYS` entry,
    but exercises the defensive check), no loss should be silently fabricated."""
    from pytorch_advanced_mode.training.losses import compute_losses, total_loss

    losses = compute_losses(outputs={}, targets={}, active_terms=())
    assert losses == {}
    try:
        total_loss(losses)
        assert False, "expected ValueError for an empty loss-terms dict"
    except ValueError as e:
        assert "No active loss terms" in str(e)


def test_supervised_stage_without_task_labels_still_trains_via_quality_signal(tmp_path):
    """After fixing the `quality` loss term to target the real, trainable
    `model_confidence` head (see training/losses.py), a stage with no task-specific
    labels (e.g. "cadence" on a real session with no cadence ground truth yet) no longer
    crashes -- it just falls back to training the self-supervised confidence-calibration
    signal, which is legitimate and useful on its own. This replaces an earlier version
    of this test that expected a hard failure; that failure was actually caused by the
    now-fixed `quality`-vs-its-own-`.detach()` no-op bug, not by "no labels" itself.
    """
    config_path = _write_small_config(tmp_path)
    session_root = tmp_path / "TEST_NOKP_SESSION"
    session_root.mkdir()
    dt_ns = int(1e9 / SAMPLE_RATE_HZ)
    for node_id in (1, 2, 3, 4):
        with (session_root / f"node_{node_id}.csi.jsonl").open("w") as f:
            for k in range(32):
                f.write(json.dumps({
                    "session_id": "TEST_NOKP_SESSION",
                    "host_received_ns": 1_000_000_000 + k * dt_ns,
                    "node_id": node_id,
                    "sequence": k,
                    "frequency_mhz": 2437,
                    "rssi_dbm": -55,
                    "noise_floor_dbm": -92,
                    "antenna_count": 1,
                    "subcarrier_count": NUM_SUBCARRIERS,
                    "i": [0] * NUM_SUBCARRIERS,
                    "q": [0] * NUM_SUBCARRIERS,
                }) + "\n")

    # Should NOT raise -- "quality" is always in every stage's active terms and always
    # has a real gradient path now, so training proceeds even with zero task labels.
    train_module.train(
        stage="cadence",
        epochs=1,
        config_path=config_path,
        data_source="real",
        sessions_dir=[session_root],
    )
