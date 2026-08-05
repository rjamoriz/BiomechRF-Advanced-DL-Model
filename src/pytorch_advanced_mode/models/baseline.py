"""Athlete digital baseline tracker (SPECIFICATIONS.md §20).

Tracks, per athlete and per metric, a running personal-reference distribution using
Welford's online algorithm (numerically stable, single-pass mean/variance), plus rolling
7-day and 28-day deviation from that baseline. This is deliberately framework-agnostic
(plain Python/NumPy) since it runs over session-level scalar summaries, not raw tensors.

Per §20.1: a baseline SHALL require multiple pain-free, non-fatigued sessions across at
least three days, and SHALL be conditional on speed/gradient/footwear/surface/geometry/
training-phase/signal-quality. This class stores that context per data point so callers
can filter/condition before computing a baseline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class BaselineSample:
    date: str
    value: float
    speed_kmh: float
    gradient_pct: float
    footwear_id: str
    surface: str
    training_phase: str
    signal_confidence: float
    pain_pre_0_10: int = 0


@dataclass
class WelfordAccumulator:
    """Numerically-stable online mean/variance (Welford's algorithm)."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        return self.m2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)


class AthleteBaselineTracker:
    """Per-metric personal baseline + seasonal deviation tracker for one athlete."""

    def __init__(
        self,
        athlete_id: str,
        min_sessions: int = 3,
        min_days_span: int = 3,
        deviation_windows_days: tuple[int, ...] = (7, 28),
    ) -> None:
        self.athlete_id = athlete_id
        self.min_sessions = min_sessions
        self.min_days_span = min_days_span
        self.deviation_windows_days = deviation_windows_days
        self._samples: dict[str, list[BaselineSample]] = {}
        self._accumulators: dict[str, WelfordAccumulator] = {}

    def add_sample(self, metric: str, sample: BaselineSample) -> None:
        self._samples.setdefault(metric, []).append(sample)
        # Only pain-free, non-fatigued-looking sessions (pain_pre == 0) feed the baseline
        # distribution itself (§20.1); all sessions are retained for deviation tracking.
        if sample.pain_pre_0_10 == 0:
            self._accumulators.setdefault(metric, WelfordAccumulator()).update(sample.value)

    def is_baseline_established(self, metric: str) -> bool:
        acc = self._accumulators.get(metric)
        samples = [s for s in self._samples.get(metric, []) if s.pain_pre_0_10 == 0]
        if acc is None or acc.count < self.min_sessions or len(samples) < 2:
            return False
        day_span = _date_span_days(samples[0].date, samples[-1].date)
        return day_span >= self.min_days_span

    def personal_reference(self, metric: str) -> tuple[float, float]:
        """Returns (mean, std) of the personal reference distribution."""
        acc = self._accumulators.get(metric, WelfordAccumulator())
        return acc.mean, acc.std

    def deviation_report(self, metric: str, current_date: str) -> dict:
        """§20.2: current value, reference distribution, N-day deviations, change rate."""
        if not self.is_baseline_established(metric):
            return {
                "metric": metric,
                "baseline_established": False,
                "reason": (
                    f"needs >= {self.min_sessions} pain-free sessions spanning "
                    f">= {self.min_days_span} days"
                ),
            }

        mean, std = self.personal_reference(metric)
        samples = self._samples.get(metric, [])
        current = samples[-1].value if samples else float("nan")

        report: dict = {
            "metric": metric,
            "baseline_established": True,
            "current_value": current,
            "personal_reference_mean": mean,
            "personal_reference_std": std,
            "signal_confidence": samples[-1].signal_confidence if samples else 0.0,
        }
        for window_days in self.deviation_windows_days:
            window_samples = [s for s in samples if _date_span_days(s.date, current_date) <= window_days]
            if len(window_samples) >= 2:
                window_mean = sum(s.value for s in window_samples) / len(window_samples)
                deviation = (window_mean - mean) / std if std > 1e-9 else 0.0
            else:
                deviation = 0.0
            report[f"deviation_{window_days}d_sigma"] = deviation

        return report


def _date_span_days(start: str, end: str) -> int:
    """ISO date (YYYY-MM-DD) day-span. Kept dependency-free (no external date libs)."""
    from datetime import date

    y1, m1, d1 = (int(x) for x in start.split("-"))
    y2, m2, d2 = (int(x) for x in end.split("-"))
    return abs((date(y2, m2, d2) - date(y1, m1, d1)).days)
