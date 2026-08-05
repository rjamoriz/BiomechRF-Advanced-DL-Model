"""Verifies the model's forward pass matches the §17.1 tensor contract in
SPECIFICATIONS.md, and that a backward pass produces gradients (i.e. the model is
actually trainable end to end, not just shape-correct)."""
from __future__ import annotations

import torch

from pytorch_advanced_mode.data.synthetic import generate_synthetic_batch
from pytorch_advanced_mode.models.baseline import AthleteBaselineTracker, BaselineSample
from pytorch_advanced_mode.models.biomech_rf_net import BiomechRfNet
from pytorch_advanced_mode.models.injury_risk import InjuryRiskModel
from pytorch_advanced_mode.preprocessing.csi_preprocessing import (
    hampel_filter,
    iq_to_amplitude_phase,
    quality_score,
    unwrap_phase,
)

BATCH, TIME, NODES, SUBCARRIERS = 2, 32, 4, 24


def _make_model() -> BiomechRfNet:
    return BiomechRfNet(
        num_subcarriers=SUBCARRIERS, embedding_dim=32, temporal_layers=1, temporal_heads=2
    )


def test_synthetic_batch_shapes():
    batch = generate_synthetic_batch(
        batch_size=BATCH, time_steps=TIME, num_nodes=NODES, num_subcarriers=SUBCARRIERS, seed=1
    )
    assert batch["raw_iq"].shape == (BATCH, TIME, NODES, SUBCARRIERS, 2)
    assert batch["node_mask"].shape == (BATCH, TIME, NODES)
    assert batch["subcarrier_mask"].shape == (BATCH, TIME, NODES, SUBCARRIERS)
    assert batch["node_geometry"].shape == (NODES, 6)
    assert batch["cadence_spm_target"].shape == (BATCH, TIME)


def test_preprocessing_shapes_and_ranges():
    batch = generate_synthetic_batch(
        batch_size=BATCH, time_steps=TIME, num_nodes=NODES, num_subcarriers=SUBCARRIERS, seed=2
    )
    amplitude, phase = iq_to_amplitude_phase(batch["raw_iq"])
    assert amplitude.shape == (BATCH, TIME, NODES, SUBCARRIERS)
    assert (amplitude >= 0).all()
    assert phase.shape == amplitude.shape
    assert (phase >= -torch.pi - 1e-4).all() and (phase <= torch.pi + 1e-4).all()

    unwrapped = unwrap_phase(phase, dim=-1)
    assert unwrapped.shape == phase.shape

    filtered = hampel_filter(amplitude, window=5, dim=1)
    assert filtered.shape == amplitude.shape

    q = quality_score(batch["node_mask"], batch["subcarrier_mask"])
    assert q.shape == (BATCH, TIME)
    assert (q >= 0).all() and (q <= 1).all()


def test_model_forward_matches_tensor_contract():
    batch = generate_synthetic_batch(
        batch_size=BATCH, time_steps=TIME, num_nodes=NODES, num_subcarriers=SUBCARRIERS, seed=3
    )
    model = _make_model()
    model.eval()
    with torch.no_grad():
        outputs = model(batch)

    assert outputs["cadence_spm"].shape == (BATCH, TIME)
    assert (outputs["cadence_spm"] >= 0).all()
    assert outputs["gait_phase_sin_cos"].shape == (BATCH, TIME, 2)
    # unit-circle output
    norms = outputs["gait_phase_sin_cos"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    assert outputs["stance_probability"].shape == (BATCH, TIME, 2)
    assert outputs["keypoints"].shape == (BATCH, TIME, 17, 3)
    assert outputs["keypoint_confidence"].shape == (BATCH, TIME, 17)
    assert outputs["asymmetry_features"].shape == (BATCH, TIME, 8)
    assert outputs["quality_score"].shape == (BATCH, TIME)


def test_model_is_trainable_end_to_end():
    batch = generate_synthetic_batch(
        batch_size=BATCH, time_steps=TIME, num_nodes=NODES, num_subcarriers=SUBCARRIERS, seed=4
    )
    model = _make_model()
    model.train()
    outputs = model(batch)
    loss = torch.nn.functional.smooth_l1_loss(outputs["cadence_spm"], batch["cadence_spm_target"])
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_missing_node_is_down_weighted():
    """A fully-masked-out node should not blow up the forward pass (missing-node
    robustness is required by the acquisition side per §18 masks)."""
    batch = generate_synthetic_batch(
        batch_size=1, time_steps=16, num_nodes=NODES, num_subcarriers=SUBCARRIERS, seed=5
    )
    batch["node_mask"][:, :, -1] = False
    batch["subcarrier_mask"][:, :, -1, :] = False

    model = _make_model()
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
    assert torch.isfinite(outputs["cadence_spm"]).all()
    assert torch.isfinite(outputs["keypoints"]).all()


def test_athlete_baseline_requires_minimum_sessions():
    tracker = AthleteBaselineTracker("ATHLETE_TEST", min_sessions=3, min_days_span=3)
    tracker.add_sample(
        "cadence",
        BaselineSample("2026-01-01", 172.0, 10.0, 0.0, "shoe", "treadmill", "base", 0.9),
    )
    report = tracker.deviation_report("cadence", current_date="2026-01-01")
    assert report["baseline_established"] is False

    for i, date in enumerate(["2026-01-02", "2026-01-04"]):
        tracker.add_sample(
            "cadence",
            BaselineSample(date, 172.0 + i, 10.0, 0.0, "shoe", "treadmill", "base", 0.9),
        )
    report = tracker.deviation_report("cadence", current_date="2026-01-04")
    assert report["baseline_established"] is True
    assert "deviation_7d_sigma" in report


def test_injury_risk_report_shape_matches_spec():
    model = InjuryRiskModel(input_dim=6, hidden_dim=16)
    weekly_features = torch.randn(1, 6, 6)
    report = model.risk_report(
        weekly_features,
        target="achilles_calf_overload",
        horizon_days=7,
        data_quality=0.8,
    )
    expected_keys = {
        "target", "horizon_days", "probability", "personal_baseline_probability",
        "confidence", "data_quality", "primary_contributors", "action_category",
    }
    assert expected_keys.issubset(report.keys())
    assert 0.0 <= report["probability"] <= 1.0
