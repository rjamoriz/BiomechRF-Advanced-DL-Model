#!/usr/bin/env python
"""End-to-end smoke test: synthetic 4-node CSI -> BiomechRfNet -> biomechanical outputs
-> athlete baseline -> injury-risk hazard model.

No hardware, no real CSI recordings, and no pretrained weights required. Run with:

    python scripts/quick_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pytorch_advanced_mode.data.synthetic import generate_synthetic_batch
from pytorch_advanced_mode.models.baseline import AthleteBaselineTracker, BaselineSample
from pytorch_advanced_mode.models.biomech_rf_net import BiomechRfNet
from pytorch_advanced_mode.models.injury_risk import InjuryRiskModel


def main() -> None:
    torch.manual_seed(0)

    print("1. Generating a synthetic 4-node CSI batch (§17.1 tensor contract)...")
    batch = generate_synthetic_batch(batch_size=2, time_steps=64, num_subcarriers=56, seed=42)
    for key, value in batch.items():
        print(f"   {key:24s} {tuple(value.shape)} {value.dtype}")

    print("\n2. Forward pass through BiomechRfNet (§17 architecture)...")
    model = BiomechRfNet(num_subcarriers=56, embedding_dim=64, temporal_layers=2, temporal_heads=4)
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
    for key, value in outputs.items():
        print(f"   {key:24s} {tuple(value.shape)}")

    assert outputs["cadence_spm"].shape == (2, 64)
    assert outputs["gait_phase_sin_cos"].shape == (2, 64, 2)
    assert outputs["stance_probability"].shape == (2, 64, 2)
    assert outputs["keypoints"].shape == (2, 64, 17, 3)
    assert outputs["quality_score"].min() >= 0.0 and outputs["quality_score"].max() <= 1.0
    print("   [ok] tensor contract shapes match SPECIFICATIONS.md §17.1")

    print("\n3. One training step (backward pass) on the 'cadence' stage...")
    from pytorch_advanced_mode.training.losses import compute_losses, total_loss

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    outputs = model(batch)
    losses = compute_losses(
        outputs, {"cadence_spm_target": batch["cadence_spm_target"]}, active_terms=("cadence", "quality")
    )
    loss = total_loss(losses)
    loss.backward()
    optimizer.step()
    print(f"   [ok] loss={loss.item():.4f}, gradients flowed and optimizer stepped")

    print("\n4. Athlete digital baseline tracker (§20)...")
    tracker = AthleteBaselineTracker("ATHLETE_PSEUDONYM_001")
    for i, date in enumerate(["2026-07-01", "2026-07-03", "2026-07-06", "2026-07-20"]):
        tracker.add_sample(
            "left_right_stance_asymmetry",
            BaselineSample(
                date=date,
                value=0.05 + 0.01 * i,
                speed_kmh=10.0,
                gradient_pct=0.0,
                footwear_id="SHOE_001",
                surface="treadmill",
                training_phase="base",
                signal_confidence=0.9,
            ),
        )
    report = tracker.deviation_report("left_right_stance_asymmetry", current_date="2026-07-20")
    print(f"   {report}")
    assert report["baseline_established"] is True

    print("\n5. Injury-risk hazard model (§21)...")
    risk_model = InjuryRiskModel(input_dim=12, hidden_dim=32)
    weekly_features = torch.randn(1, 8, 12)  # [B, 8 weeks, 12 predictor features]
    risk = risk_model.risk_report(
        weekly_features,
        target="patellofemoral_knee_overload",
        horizon_days=14,
        data_quality=0.91,
        primary_contributors=[
            "persistent_left_right_stance_asymmetry",
            "reduced_knee_flexion_proxy",
        ],
    )
    print(f"   {risk}")
    assert risk["target"] == "patellofemoral_knee_overload"
    assert risk["horizon_days"] == 14
    assert 0.0 <= risk["probability"] <= 1.0

    print("\nAll smoke-test steps passed.")


if __name__ == "__main__":
    main()
