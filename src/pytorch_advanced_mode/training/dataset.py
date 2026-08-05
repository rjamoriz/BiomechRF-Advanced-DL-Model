"""Windowed CSI Dataset (SPECIFICATIONS.md §18 step 11: "window data with overlap").

Two dataset implementations:
  - `SyntheticCsiWindowDataset` -- for architecture/training-loop development, no
    hardware required.
  - `RealCsiSessionDataset` -- windows one or more sessions captured with
    `acquisition/udp_capture.py` (real ESP32 CSI) into the same tensor contract, so
    `training/train.py` can switch between them with a single `--data-source` flag.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from ..acquisition.session_loader import LoadedSession, load_session
from ..data.synthetic import generate_synthetic_batch


class SyntheticCsiWindowDataset(Dataset):
    """Deterministic (seeded) synthetic dataset of pre-cut CSI windows.

    Each item is one already-windowed sample (§18 windowing is treated as an offline/
    upstream step here; `num_windows` just controls dataset size for the DataLoader).
    """

    def __init__(
        self,
        num_windows: int = 256,
        time_steps: int = 128,
        num_nodes: int = 4,
        num_subcarriers: int = 56,
        seed: int = 0,
        source_fn: Callable[..., dict[str, torch.Tensor]] = generate_synthetic_batch,
    ) -> None:
        self.num_windows = num_windows
        self.time_steps = time_steps
        self.num_nodes = num_nodes
        self.num_subcarriers = num_subcarriers
        self.seed = seed
        self.source_fn = source_fn

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        batch = self.source_fn(
            batch_size=1,
            time_steps=self.time_steps,
            num_nodes=self.num_nodes,
            num_subcarriers=self.num_subcarriers,
            seed=self.seed + index,
        )
        # Squeeze the batch dim (DataLoader's default collate re-adds it); node_geometry
        # has no batch dim to begin with.
        item = {}
        for key, value in batch.items():
            item[key] = value.squeeze(0) if value.dim() > 2 or key != "node_geometry" else value
        return item


class RealCsiSessionDataset(Dataset):
    """Windows one or more real captured sessions (see `acquisition/session_loader.py`)
    into fixed-size, tensor-contract-matching samples.

    Every window is required to come from a single session (no windows spanning a
    session boundary), and windows with fewer than `min_valid_fraction` valid
    (node_mask) timesteps are dropped -- a window where 3 of 4 nodes went dark for most
    of it is exactly the "low signal confidence" data §18 says not to silently trust.
    """

    def __init__(
        self,
        session_dirs: list[Path],
        window_size: int = 128,
        window_stride: int = 32,
        num_subcarriers: int = 56,
        sample_rate_hz: float = 20.0,
        min_valid_fraction: float = 0.5,
        require_keypoints: bool = False,
    ) -> None:
        self.window_size = window_size
        self.sessions: list[LoadedSession] = []
        self.index: list[tuple[int, int]] = []  # (session_idx, start_bin)

        for session_dir in session_dirs:
            session = load_session(
                Path(session_dir),
                num_subcarriers=num_subcarriers,
                sample_rate_hz=sample_rate_hz,
            )
            if require_keypoints and session.keypoints is None:
                print(f"[RealCsiSessionDataset] skipping {session_dir}: no keypoints.jsonl "
                      f"found and require_keypoints=True")
                continue

            session_idx = len(self.sessions)
            self.sessions.append(session)
            total_bins = session.raw_iq.shape[0]
            for start in range(0, max(1, total_bins - window_size + 1), window_stride):
                window_valid = session.node_mask[start : start + window_size].mean()
                if window_valid >= min_valid_fraction:
                    self.index.append((session_idx, start))

        if not self.index:
            raise ValueError(
                "No valid windows produced from the given sessions -- check "
                "min_valid_fraction, window_size, and that node files actually contain data."
            )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        session_idx, start = self.index[idx]
        session = self.sessions[session_idx]
        end = start + self.window_size

        def _slice(array: np.ndarray) -> torch.Tensor:
            window = array[start:end]
            if window.shape[0] < self.window_size:
                pad_width = [(0, self.window_size - window.shape[0])] + [(0, 0)] * (window.ndim - 1)
                window = np.pad(window, pad_width, mode="edge")
            return torch.from_numpy(window.copy())

        item = {
            "raw_iq": _slice(session.raw_iq).float(),
            "node_mask": _slice(session.node_mask).bool(),
            "subcarrier_mask": _slice(session.subcarrier_mask).bool(),
            "node_geometry": torch.from_numpy(session.node_geometry.copy()).float(),
            "treadmill": _slice(session.treadmill).float(),
        }
        if session.keypoints is not None:
            keypoints_window = _slice(session.keypoints).float()
            # torch<2.1 doesn't accept a tuple `dim` for .any(); chain two reductions
            # (over the XYZ axis, then over the joint axis) instead.
            valid = ~torch.isnan(keypoints_window).any(dim=-1).any(dim=-1)
            item["keypoints_target"] = torch.nan_to_num(keypoints_window, nan=0.0)
            item["keypoints_valid"] = valid
        return item


def build_dataset(
    data_source: str,
    config: dict,
    session_dirs: list[Path] | None = None,
) -> Dataset:
    """Single entrypoint used by `training/train.py --data-source {synthetic,real}`."""
    data_cfg = config["data"]
    if data_source == "synthetic":
        return SyntheticCsiWindowDataset(
            num_windows=64,
            time_steps=data_cfg["window_size"],
            num_nodes=data_cfg["num_nodes"],
            num_subcarriers=data_cfg["num_subcarriers"],
        )
    if data_source == "real":
        if not session_dirs:
            raise ValueError("--data-source real requires at least one --sessions-dir entry")
        return RealCsiSessionDataset(
            session_dirs=session_dirs,
            window_size=data_cfg["window_size"],
            window_stride=data_cfg["window_stride"],
            num_subcarriers=data_cfg["num_subcarriers"],
            sample_rate_hz=data_cfg["sample_rate_hz"],
        )
    raise ValueError(f"Unknown data_source '{data_source}', expected 'synthetic' or 'real'")
