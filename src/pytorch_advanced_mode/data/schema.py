"""Data schemas for the four-node Biomechanic RF pipeline.

Mirrors SPECIFICATIONS.md §13 (CSI wire data) and §14 (session metadata).
These are plain dataclasses (no ML framework dependency) so they can be reused
by the acquisition side (`biomech_rf/acquisition/`) as well as this training code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NodeGeometry:
    """Fixed physical placement of one ESP32-S3 CSI node (§6: four-node geometry)."""

    node_id: str
    x_m: float
    y_m: float
    z_m: float
    yaw_deg: float
    pitch_deg: float

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        # 6-dim geometry vector consumed by cross-node attention (§17.1: node_geometry [4, 6]).
        # The leading slot is reserved for a learned/known antenna-gain scalar (default 1.0).
        return (1.0, self.x_m, self.y_m, self.z_m, self.yaw_deg, self.pitch_deg)


@dataclass
class CsiFrame:
    """One raw CSI packet from a single node (§13)."""

    node_id: str
    seq: int
    timestamp_ns: int
    rssi_dbm: float
    noise_floor_dbm: float
    # iq[s][0] = I, iq[s][1] = Q for subcarrier s
    iq: list[list[float]]
    valid_subcarrier_mask: Optional[list[bool]] = None


@dataclass
class SessionMetadata:
    """Recording-session metadata (§14)."""

    session_id: str
    athlete_pseudonym: str
    date: str
    sport: str = "run"
    surface: str = "treadmill"
    speed_kmh: float = 0.0
    gradient_pct: float = 0.0
    footwear_id: str = ""
    training_phase: str = "base"
    pain_pre_0_10: int = 0
    pain_post_0_10: int = 0
    node_geometry: list[NodeGeometry] = field(default_factory=list)


@dataclass
class TrainingExposure:
    """Training-load record used as an injury-risk predictor group (§21.2, §22.2)."""

    session_id: str
    athlete_id: str
    date: str
    duration_min: float
    distance_km: float
    session_rpe: int
    high_intensity_min: float = 0.0
    elevation_gain_m: float = 0.0
    pain_pre_0_10: int = 0
    pain_post_0_10: int = 0


@dataclass
class InjuryEvent:
    """Injury label record (§22.1). Labels SHALL be reviewed/versioned per spec."""

    injury_event_id: str
    athlete_id: str
    onset_date: str
    region: str
    side: str
    diagnosis_family: str
    severity: str
    time_loss: bool
    time_loss_days: int = 0
    confirmed_by: str = ""
    recurrence: bool = False
