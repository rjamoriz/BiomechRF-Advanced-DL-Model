"""Injury-risk trend model: discrete-time hazard model (SPECIFICATIONS.md §21).

Per §21.1, there SHALL NOT be one generic undefined "injury probability" — each target
requires an anatomical region/diagnosis family, side, event definition, severity
definition, and prediction horizon. This module implements the §21.3 "preferred
modelling approach": a longitudinal discrete-time survival/hazard model rather than a
single static binary classifier, with one calibrated hazard head per (target, horizon).

Input window: previous 4-12 weeks of features (§21.2 predictor groups: RF biomechanics,
training exposure, athlete context) -> Output: hazard/probability of each defined event
in 7/14/28 days (§21.3).
"""
from __future__ import annotations

import torch
import torch.nn as nn

DEFAULT_TARGETS = (
    "achilles_calf_overload",
    "patellofemoral_knee_overload",
    "hip_pelvic_stability_overload",
    "hamstring_posterior_chain_overload",
)
DEFAULT_HORIZONS_DAYS = (7, 14, 28)


class InjuryRiskModel(nn.Module):
    """Discrete-time hazard model over a multi-week feature window.

    A small temporal encoder (GRU) summarizes the input window, then one linear+sigmoid
    "hazard head" per (target, horizon) pair produces a calibratable probability. Using
    per-horizon heads (rather than one head asked to predict all horizons) lets each
    horizon be calibrated independently, as required by §21.4's calibration display.
    """

    def __init__(
        self,
        input_dim: int,
        targets: tuple[str, ...] = DEFAULT_TARGETS,
        horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.targets = targets
        self.horizons_days = horizons_days

        self.temporal_encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hazard_heads = nn.ModuleDict(
            {
                f"{target}__{horizon}d": nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.GELU(),
                    nn.Linear(hidden_dim // 2, 1),
                )
                for target in targets
                for horizon in horizons_days
            }
        )
        # Personal-baseline probability calibration offset per target/horizon, so the
        # dashboard can report "probability" alongside "personal_baseline_probability"
        # (§21.4) without re-running the whole model on a synthetic baseline window.
        self.baseline_logit_offset = nn.ParameterDict(
            {key: nn.Parameter(torch.zeros(1)) for key in self.hazard_heads}
        )

    def forward(self, weekly_features: torch.Tensor) -> dict[str, dict[int, torch.Tensor]]:
        """
        Args:
            weekly_features: [B, W, F] — W weeks (4-12 per §21.3) of predictor-group
                features (RF biomechanics + training exposure + athlete context, already
                concatenated upstream).
        Returns:
            nested dict: risk[target][horizon_days] = {"probability": [B], "personal_baseline_probability": [B]}
        """
        _, hidden = self.temporal_encoder(weekly_features)
        summary = hidden[-1]  # [B, hidden_dim] — final layer's last hidden state

        risk: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        for target in self.targets:
            risk[target] = {}
            for horizon in self.horizons_days:
                key = f"{target}__{horizon}d"
                logit = self.hazard_heads[key](summary).squeeze(-1)  # [B]
                probability = torch.sigmoid(logit)
                baseline_probability = torch.sigmoid(logit + self.baseline_logit_offset[key])
                risk[target][horizon] = {
                    "probability": probability,
                    "personal_baseline_probability": baseline_probability,
                }
        return risk

    def risk_report(
        self,
        weekly_features: torch.Tensor,
        target: str,
        horizon_days: int,
        data_quality: float,
        primary_contributors: list[str] | None = None,
    ) -> dict:
        """Build the exact §21.4 required output shape for one (target, horizon)."""
        with torch.no_grad():
            outputs = self.forward(weekly_features)
        cell = outputs[target][horizon_days]
        probability = float(cell["probability"].mean().item())
        baseline_probability = float(cell["personal_baseline_probability"].mean().item())

        return {
            "target": target,
            "horizon_days": horizon_days,
            "probability": round(probability, 4),
            "personal_baseline_probability": round(baseline_probability, 4),
            "confidence": _confidence_bucket(data_quality),
            "data_quality": round(float(data_quality), 4),
            "primary_contributors": primary_contributors or [],
            "action_category": _action_category(probability, baseline_probability),
        }


def _confidence_bucket(data_quality: float) -> str:
    if data_quality >= 0.85:
        return "high"
    if data_quality >= 0.6:
        return "moderate"
    return "low"


def _action_category(probability: float, baseline_probability: float) -> str:
    # Deliberately conservative wording (§2.1/§27): never "diagnose" or "guarantee".
    delta = probability - baseline_probability
    if probability >= 0.5 or delta >= 0.25:
        return "recommend_clinical_follow_up"
    if probability >= 0.2 or delta >= 0.1:
        return "monitor_and_repeat_assessment"
    return "no_action_needed"
