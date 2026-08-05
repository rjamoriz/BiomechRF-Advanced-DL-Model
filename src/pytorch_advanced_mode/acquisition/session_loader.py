"""Loads a real captured session (per-node `.csi.jsonl` files from
`acquisition/udp_capture.py` + `session_metadata.yaml` + `node_geometry.yaml`) into the
in-memory arrays `training/dataset.py::RealCsiSessionDataset` slices into windows.

Kept separate from `dataset.py` so the "read raw files off disk" concern is independently
testable from the "cut into overlapping windows for a DataLoader" concern.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..data.schema import NodeGeometry

# §18 rule 14: "never silently interpolate large gaps". A node's frame is only assigned
# to a time bin if it falls within half a sample period of the bin centre; otherwise that
# node is marked absent (node_mask=False) at that timestep rather than guessing a value.
_ALIGNMENT_TOLERANCE_FRACTION = 0.5


@dataclass
class LoadedSession:
    session_id: str
    raw_iq: np.ndarray  # [T_total, N, S, 2] float32
    node_mask: np.ndarray  # [T_total, N] bool
    subcarrier_mask: np.ndarray  # [T_total, N, S] bool
    node_ids: list[int]  # node_ids[n] = firmware node_id for column n
    node_geometry: np.ndarray  # [N, 6] float32
    treadmill: np.ndarray  # [T_total, 2] float32: (speed_kmh, gradient_pct)
    keypoints: np.ndarray | None = None  # [T_total, J, 3] float32, if labels are present
    timestamps_ns: np.ndarray | None = None  # [T_total] int64, per-bin centre time


def _read_jsonl(path: Path) -> list[dict]:
    frames = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return frames


def _load_node_geometry(path: Path | None, node_ids: list[int]) -> np.ndarray:
    if path is None or not path.exists():
        # Fall back to an "unknown geometry" placeholder: identity gain, all at origin.
        # This still lets the model run, but cross-node attention loses its main signal --
        # a warning is the right level here, not a hard failure (you may be debugging the
        # capture pipeline itself before geometry has been surveyed).
        print(f"[RealCsiSessionDataset] WARNING: no node_geometry.yaml found at {path}; "
              f"using placeholder (0,0,0) geometry for {len(node_ids)} nodes.")
        return np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in node_ids], dtype=np.float32)

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    by_id = {int(entry["node_id"]): entry for entry in raw["nodes"]}
    rows = []
    for node_id in node_ids:
        if node_id not in by_id:
            raise ValueError(f"node_geometry.yaml is missing an entry for node_id={node_id}")
        entry = by_id[node_id]
        geometry = NodeGeometry(
            node_id=str(node_id),
            x_m=entry["x_m"],
            y_m=entry["y_m"],
            z_m=entry["z_m"],
            yaw_deg=entry["yaw_deg"],
            pitch_deg=entry["pitch_deg"],
        )
        rows.append(geometry.as_tuple())
    return np.array(rows, dtype=np.float32)


def _load_treadmill_profile(metadata_path: Path | None) -> tuple[float, float]:
    if metadata_path is None or not metadata_path.exists():
        return 0.0, 0.0
    with metadata_path.open("r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    protocol = meta.get("protocol", {})
    return float(protocol.get("speed_kph", 0.0)), float(protocol.get("gradient_percent", 0.0))


def load_session(
    session_dir: Path,
    num_subcarriers: int,
    sample_rate_hz: float = 20.0,
    node_geometry_path: Path | None = None,
    session_metadata_path: Path | None = None,
    keypoints_path: Path | None = None,
) -> LoadedSession:
    """Read one recorded session directory and produce dense, time-aligned arrays.

    Args:
        session_dir: directory containing `node_<id>.csi.jsonl` files (one per node, as
            written by `acquisition/udp_capture.py`).
        num_subcarriers: target subcarrier axis size. Frames with more subcarriers are
            truncated; frames with fewer are zero-padded and marked invalid in
            `subcarrier_mask` beyond their real count (never fabricated).
        sample_rate_hz: the common time grid to bin frames onto.
        node_geometry_path: defaults to `<session_dir>/../node_geometry.yaml` if None.
        session_metadata_path: defaults to `<session_dir>/session_metadata.yaml` if None.
        keypoints_path: optional `<session_dir>/keypoints.jsonl` with paired 3D labels
            (e.g. from a synced camera/mocap reference system, §2.2), each line
            `{"host_received_ns": ..., "keypoints": [[x,y,z], ...17 entries...]}`.
    """
    session_dir = Path(session_dir)
    node_files = sorted(session_dir.glob("node_*.csi.jsonl"))
    if not node_files:
        raise FileNotFoundError(f"No node_*.csi.jsonl files found in {session_dir}")

    node_ids: list[int] = []
    per_node_frames: dict[int, list[dict]] = {}
    for path in node_files:
        # `Path.stem` only strips the last suffix, so "node_1.csi.jsonl" -> "node_1.csi";
        # strip the full ".csi.jsonl" suffix explicitly instead.
        node_id = int(path.name.removesuffix(".csi.jsonl").split("_")[1])
        frames = _read_jsonl(path)
        if not frames:
            print(f"[RealCsiSessionDataset] WARNING: {path} is empty, skipping node {node_id}")
            continue
        node_ids.append(node_id)
        per_node_frames[node_id] = frames

    if not node_ids:
        raise FileNotFoundError(f"All node files in {session_dir} were empty")
    node_ids.sort()
    num_nodes = len(node_ids)

    dt_ns = int(1e9 / sample_rate_hz)
    tolerance_ns = int(dt_ns * _ALIGNMENT_TOLERANCE_FRACTION)

    all_times = [f["host_received_ns"] for frames in per_node_frames.values() for f in frames]
    t_start, t_end = min(all_times), max(all_times)
    num_bins = max(1, int((t_end - t_start) / dt_ns) + 1)
    bin_centers = t_start + np.arange(num_bins) * dt_ns

    raw_iq = np.zeros((num_bins, num_nodes, num_subcarriers, 2), dtype=np.float32)
    node_mask = np.zeros((num_bins, num_nodes), dtype=bool)
    subcarrier_mask = np.zeros((num_bins, num_nodes, num_subcarriers), dtype=bool)

    for col, node_id in enumerate(node_ids):
        frames = per_node_frames[node_id]
        frame_times = np.array([f["host_received_ns"] for f in frames])
        # For each time bin, find the nearest real frame from this node (searchsorted is
        # O(log n) per bin instead of O(n) -- matters once sessions run to minutes @ 20 Hz).
        insert_idx = np.searchsorted(frame_times, bin_centers)
        for bin_idx in range(num_bins):
            candidates = [c for c in (insert_idx[bin_idx] - 1, insert_idx[bin_idx]) if 0 <= c < len(frames)]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda c: abs(frame_times[c] - bin_centers[bin_idx]))
            if abs(frame_times[nearest] - bin_centers[bin_idx]) > tolerance_ns:
                continue  # no frame close enough -- leave node_mask False, no interpolation

            frame = frames[nearest]
            valid_n = min(len(frame["i"]), num_subcarriers)
            raw_iq[bin_idx, col, :valid_n, 0] = frame["i"][:valid_n]
            raw_iq[bin_idx, col, :valid_n, 1] = frame["q"][:valid_n]
            subcarrier_mask[bin_idx, col, :valid_n] = True
            node_mask[bin_idx, col] = True

    node_geometry = _load_node_geometry(
        node_geometry_path or (session_dir.parent / "node_geometry.yaml"), node_ids
    )
    speed_kmh, gradient_pct = _load_treadmill_profile(
        session_metadata_path or (session_dir / "session_metadata.yaml")
    )
    treadmill = np.zeros((num_bins, 2), dtype=np.float32)
    treadmill[:, 0] = speed_kmh
    treadmill[:, 1] = gradient_pct

    keypoints = None
    resolved_keypoints_path = keypoints_path or (session_dir / "keypoints.jsonl")
    if resolved_keypoints_path is not None and Path(resolved_keypoints_path).exists():
        kp_frames = _read_jsonl(Path(resolved_keypoints_path))
        kp_times = np.array([f["host_received_ns"] for f in kp_frames])
        num_joints = len(kp_frames[0]["keypoints"])
        keypoints = np.full((num_bins, num_joints, 3), np.nan, dtype=np.float32)
        kp_insert_idx = np.searchsorted(kp_times, bin_centers)
        for bin_idx in range(num_bins):
            candidates = [c for c in (kp_insert_idx[bin_idx] - 1, kp_insert_idx[bin_idx]) if 0 <= c < len(kp_frames)]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda c: abs(kp_times[c] - bin_centers[bin_idx]))
            if abs(kp_times[nearest] - bin_centers[bin_idx]) <= tolerance_ns:
                keypoints[bin_idx] = np.array(kp_frames[nearest]["keypoints"], dtype=np.float32)

    session_id = per_node_frames[node_ids[0]][0].get("session_id", session_dir.name)
    return LoadedSession(
        session_id=session_id,
        raw_iq=raw_iq,
        node_mask=node_mask,
        subcarrier_mask=subcarrier_mask,
        node_ids=node_ids,
        node_geometry=node_geometry,
        treadmill=treadmill,
        keypoints=keypoints,
        timestamps_ns=bin_centers,
    )
