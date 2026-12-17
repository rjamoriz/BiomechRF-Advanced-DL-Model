"""Leave-one-day-out training scaffold for PairedMotionNet on P1 archives (derived, read only).

CSI amplitude and its masks are the only model inputs. Labels come from the archive's own gated
masks, which the harness sets only for windows that passed the local RF checks, an intact camera
stride chain, an independent cadence check and a matched empty-belt control. Camera arrays are
never read. Training refuses unless readiness passes. ``--synthetic`` runs the same code on
generated archives; its numbers say nothing about any athlete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ..models import paired_motion as model_module
from ..models.paired_motion import CARRIERS, NODES, OUTPUTS, RATE_HZ, WINDOW, PairedMotionNet, _csi_arrays
from ..models.paired_motion_trace import NULL_CARRIERS

ARCHIVE = "paired_motion.npz"
METHOD_VERSION = "1.0"
FORMAT = "biomechrf.paired_motion.checkpoint/1"
TARGETS = OUTPUTS[1:]
UNITS = ("Hz", "LL", "deg")
# Loss-scale floors per target. 0.125 Hz is the P1 cadence agreement tolerance (7.5 steps/min); the
# other two are provisional until the camera proxies' stride-to-stride repeatability is measured.
SCALE_FLOOR = (0.125, 0.01, 1.0)
MIN_DAYS = 3  # leave-one-day-out then keeps at least two training days per fold
MIN_DISJOINT = 4  # non-overlapping 8 s windows per day, for movement and for empty belt
DEFAULTS = {"epochs": 20, "batch_size": 16, "lr": 1e-3, "weight_decay": 1e-2, "seed": 0}
LABEL_KEYS = {"derived", "method_version", "session_id", "activity", "origin_s", "node_ids", "targets",
              "target_mask", "target_names", "target_units", "runner_target", "runner_mask",
              "negative_mask", "local_ok"}


@dataclass(eq=False)
class Session:
    path: Path
    session_id: str
    athlete: str | None
    day: str
    activity: str
    sha256: str
    starts: np.ndarray
    amplitude: np.ndarray
    node_mask: np.ndarray
    subcarrier_mask: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    runner: np.ndarray
    runner_mask: np.ndarray

    @property
    def labelled(self) -> np.ndarray:
        """Windows with at least one movement target."""
        return np.flatnonzero(self.target_mask.any(1))

    @property
    def negatives(self) -> np.ndarray:
        """Empty-belt windows labelled for the runner head only."""
        return np.flatnonzero(self.runner_mask & ~self.runner)

    @property
    def used(self) -> np.ndarray:
        return np.flatnonzero(self.target_mask.any(1) | self.runner_mask)


def _text(data, key: str) -> str:
    value = data[key]
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"{key} must be a string")
    return str(value)


def _flags(data, key: str, shape: tuple[int, ...]) -> np.ndarray:
    value = data[key]
    if value.shape != shape or value.dtype != np.bool_:
        raise ValueError(f"{key} must be bool {list(shape)}")
    return value


def _athlete(metadata: Path) -> str | None:
    if not metadata.is_file():
        return None
    found = re.search(r"^athlete_id:\s*([^\s#]+)", metadata.read_text(errors="replace"), re.M)
    return found.group(1) if found else None


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _session(path: Path, data) -> Session:
    _, starts, amplitude, nodes, carriers = _csi_arrays(data)
    missing = LABEL_KEYS.difference(data.files)
    if missing:
        raise ValueError(f"missing P1 keys: {sorted(missing)}")
    derived = data["derived"]
    if derived.shape != () or derived.dtype != np.bool_ or not derived:
        raise ValueError("archive must be marked derived")
    if _text(data, "method_version") != METHOD_VERSION:
        raise ValueError(f"method_version must be {METHOD_VERSION}")
    if tuple(data["target_names"].tolist()) != TARGETS or tuple(data["target_units"].tolist()) != UNITS:
        raise ValueError(f"targets must be {list(TARGETS)} in {list(UNITS)}")
    origin = data["origin_s"]
    if origin.shape != () or origin.dtype.kind != "f" or not np.isfinite(origin):
        raise ValueError("origin_s must be a finite host-clock time")
    count = len(starts)
    targets = data["targets"]
    if targets.shape != (count, len(TARGETS)) or targets.dtype != np.float32:
        raise ValueError(f"targets must be float32 [{count},{len(TARGETS)}]")
    target_mask = _flags(data, "target_mask", (count, len(TARGETS)))
    runner = _flags(data, "runner_target", (count,))
    runner_mask = _flags(data, "runner_mask", (count,))
    negative = _flags(data, "negative_mask", (count,))
    local_ok = _flags(data, "local_ok", (count,))
    activity = _text(data, "activity")

    labels = [targets[target_mask[:, j], j] for j in range(len(TARGETS))]
    if not all(np.isfinite(v).all() for v in labels) or (labels[0] <= 0).any() or (labels[1] < 0).any():
        raise ValueError("labels must be finite, step_hz > 0 and vertical_excursion >= 0")
    if (target_mask[:, 1:].any(1) & ~target_mask[:, 0]).any():
        raise ValueError("vertical_excursion and trunk_deg labels need a step_hz label in the same window")
    if (runner & ~runner_mask).any() or (negative & (runner | ~runner_mask)).any():
        raise ValueError("runner_target and negative_mask must lie inside runner_mask and not overlap")
    if ((target_mask.any(1) | runner_mask) & ~local_ok).any():
        raise ValueError("a labelled window failed the local RF checks")
    if activity == "empty_belt" and (target_mask.any() or runner.any()):
        raise ValueError("empty-belt archives cannot carry movement labels")
    if activity != "empty_belt" and negative.any():
        raise ValueError("only empty-belt archives provide negative windows")
    observed = amplitude[nodes[:, :, None] & carriers[None]]
    if not np.isfinite(observed).all() or (observed < 0).any():
        raise ValueError("amplitude must be finite and nonnegative at valid samples")
    return Session(
        path=path, session_id=_text(data, "session_id"), athlete=_athlete(path.parent / "session_metadata.yaml"),
        day=datetime.fromtimestamp(float(origin)).date().isoformat(), activity=activity, sha256=_digest(path),
        starts=starts, amplitude=amplitude, node_mask=nodes, subcarrier_mask=carriers, targets=targets,
        target_mask=target_mask, runner=runner, runner_mask=runner_mask)


def read_archive(path: str | Path) -> Session:
    """Validate one P1 archive and load its CSI, masks and gated labels (never camera arrays)."""
    path = Path(path)
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: expected an NPZ archive")
    with archive as data:
        try:
            return _session(path, data)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc


def find_archives(item: str | Path) -> list[Path]:
    """Accept an archive, a session directory or a recordings root (one level of sessions)."""
    item = Path(item)
    if item.is_file():
        return [item.resolve()]
    if (item / ARCHIVE).is_file():
        return [(item / ARCHIVE).resolve()]
    if item.is_dir():
        return [p.resolve() for p in sorted(item.glob(f"*/{ARCHIVE}"))]
    raise FileNotFoundError(item)


def load_sessions(paths: list[str | Path]) -> tuple[list[Session], list[dict]]:
    found: dict[Path, None] = {}
    errors = []
    for item in paths:
        archives = find_archives(item)
        if not archives:
            errors.append({"path": str(item), "error": f"{item}: no {ARCHIVE}; run make paired-motion SESSION=<id>"})
        found.update(dict.fromkeys(archives))
    sessions = []
    for path in found:
        try:
            sessions.append(read_archive(path))
        except ValueError as exc:
            errors.append({"path": str(path), "error": str(exc)})
    return sessions, errors


def disjoint(session: Session, indices: np.ndarray) -> np.ndarray:
    """Greedy non-overlapping subset of windows (starts are ascending)."""
    keep, last = [], None
    for i in indices:
        if last is None or session.starts[i] >= last + WINDOW:
            keep.append(int(i))
            last = session.starts[i]
    return np.asarray(keep, dtype=int)


def readiness(sessions: list[Session], errors: list[dict] = ()) -> dict:
    """Training gate: enough labelled days for leave-one-day-out, one athlete, no broken archives."""
    days: dict[str, dict] = {}
    rows = []
    for s in sessions:
        moving, empty = disjoint(s, s.labelled), disjoint(s, s.negatives)
        rows.append({"session": s.session_id, "day": s.day, "activity": s.activity, "athlete": s.athlete,
                     "windows": len(s.starts), "labelled": len(s.labelled), "negatives": len(s.negatives),
                     "labelled_disjoint": len(moving), "negative_disjoint": len(empty)})
        day = days.setdefault(s.day, {"day": s.day, "sessions": [], "labelled_disjoint": 0, "negative_disjoint": 0})
        day["sessions"].append(s.session_id)
        day["labelled_disjoint"] += len(moving)
        day["negative_disjoint"] += len(empty)
    for day in days.values():
        day["eligible"] = day["labelled_disjoint"] >= MIN_DISJOINT and day["negative_disjoint"] >= MIN_DISJOINT
    eligible = sorted(d for d, v in days.items() if v["eligible"])
    athletes = sorted({s.athlete or "unknown" for s in sessions if len(s.labelled)})
    ids = [s.session_id for s in sessions]
    reasons = []
    if errors:
        reasons.append(f"{len(errors)} path(s) without a valid P1 archive")
    if len(eligible) < MIN_DAYS:
        reasons.append(f"{len(eligible)} of {MIN_DAYS} required days have >= {MIN_DISJOINT} non-overlapping "
                       f"labelled movement windows and >= {MIN_DISJOINT} empty-belt windows")
    if len(athletes) > 1:
        reasons.append(f"labelled sessions from {len(athletes)} athletes ({', '.join(athletes)}); "
                       "train one personal model at a time")
    if len(set(ids)) != len(ids):
        reasons.append("duplicate session ids")
    return {"ready": not reasons, "eligible_days": eligible, "athletes": athletes,
            "rules": {"min_days": MIN_DAYS, "min_disjoint_windows": MIN_DISJOINT, "window_s": WINDOW / RATE_HZ,
                      "split": "leave one day out; whole sessions and their same-day controls stay together"},
            "days": [days[d] for d in sorted(days)], "sessions": rows, "errors": list(errors), "reasons": reasons}


Item = tuple[Session, int]


def select(sessions: list[Session], days: set[str], *, evaluation: bool = False) -> list[Item]:
    """All labelled windows of the given days; non-overlapping ones only for evaluation."""
    items = []
    for s in sessions:
        if s.day in days:
            for i in (disjoint(s, s.used) if evaluation else s.used):
                items.append((s, int(i)))
    return items


class Windows(Dataset):
    def __init__(self, items: list[Item]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        s, w = self.items[index]
        rows = slice(int(s.starts[w]), int(s.starts[w]) + WINDOW)
        return {"amplitude": torch.from_numpy(s.amplitude[rows].copy()),
                "node_mask": torch.from_numpy(s.node_mask[rows].copy()),
                "subcarrier_mask": torch.from_numpy(s.subcarrier_mask.copy()),
                "targets": torch.from_numpy(s.targets[w].copy()),
                "target_mask": torch.from_numpy(s.target_mask[w].copy()),
                "runner": torch.tensor(bool(s.runner[w])),
                "runner_mask": torch.tensor(bool(s.runner_mask[w]))}


def _labels(items: list[Item]) -> tuple[np.ndarray, ...]:
    t = np.array([s.targets[w] for s, w in items], dtype=np.float64).reshape(-1, len(TARGETS))
    m = np.array([s.target_mask[w] for s, w in items], dtype=bool).reshape(-1, len(TARGETS))
    r = np.array([s.runner[w] for s, w in items], dtype=bool)
    rm = np.array([s.runner_mask[w] for s, w in items], dtype=bool)
    return t, m, r, rm


def label_stats(items: list[Item]) -> dict:
    """Training-split statistics only: loss scales, personal means and the cadence-only fit."""
    t, m, r, rm = _labels(items)
    mean, scale, cadence = [], [], []
    for j, floor in enumerate(SCALE_FLOOR):
        v = t[m[:, j], j]
        mean.append(float(v.mean()) if len(v) else None)
        scale.append(max(float(v.std(ddof=1)) if len(v) > 1 else 0.0, floor))
        x, y = t[m[:, j], 0], v
        # Oracle cadence: the camera's own step frequency, stricter than any RF cadence estimate.
        fit = j > 0 and len(v) >= 3 and np.ptp(x) >= 1 / 60
        cadence.append([float(c) for c in np.polyfit(x, y, 1)] if fit else None)
    prevalence = float(r[rm].mean()) if rm.any() else None
    return {"mean": mean, "scale": scale, "cadence_fit": cadence, "runner_prevalence": prevalence,
            "windows": len(items), "labelled": [int(c) for c in m.sum(0)], "runner_labelled": int(rm.sum())}


def _init_head(model: PairedMotionNet, stats: dict) -> None:
    """Start the heads near the training means (inverse softplus for the nonnegative ones)."""
    with torch.no_grad():
        bias = model.head.bias
        p = stats["runner_prevalence"]
        if p is not None:
            p = min(max(p, 0.05), 0.95)
            bias[0] = math.log(p / (1 - p))
        for j, mean in enumerate(stats["mean"]):
            if mean is not None:
                bias[j + 1] = math.log(math.expm1(max(mean, 1e-3))) if j < 2 else mean


def masked_loss(outputs: dict[str, Tensor], batch: dict[str, Tensor], scale: Tensor) -> tuple[Tensor, dict]:
    """Mean over heads present in the batch; each head only on its labelled windows."""
    terms = {}
    m = batch["runner_mask"]
    if m.any():
        terms["runner_logit"] = F.binary_cross_entropy_with_logits(outputs["runner_logit"][m], batch["runner"][m].float())
    for j, key in enumerate(TARGETS):
        m = batch["target_mask"][:, j]
        if m.any():
            terms[key] = F.huber_loss(outputs[key][m] / scale[j], batch["targets"][m, j] / scale[j], delta=1.0)
    if not terms:
        raise ValueError("batch has no labels")
    return torch.stack(list(terms.values())).mean(), {k: float(v) for k, v in terms.items()}


def fit(items: list[Item], *, epochs: int, batch_size: int, lr: float, weight_decay: float,
        seed: int) -> tuple[PairedMotionNet, dict, list[float]]:
    if not items:
        raise ValueError("no training windows")
    stats = label_stats(items)
    scale = torch.tensor(stats["scale"], dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = PairedMotionNet()
    _init_head(model, stats)
    loader = DataLoader(Windows(items), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    for _ in range(epochs):
        total = 0.0
        for batch in loader:
            outputs = model(batch["amplitude"], batch["node_mask"], batch["subcarrier_mask"])
            loss, _ = masked_loss(outputs, batch, scale)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(batch["amplitude"])
        history.append(total / len(items))
    model.eval()
    return model, stats, history


@torch.no_grad()
def predict(model: PairedMotionNet, items: list[Item], batch_size: int = 64) -> dict[str, np.ndarray]:
    out: dict[str, list] = {key: [] for key in OUTPUTS}
    for batch in DataLoader(Windows(items), batch_size=batch_size):
        result = model(batch["amplitude"], batch["node_mask"], batch["subcarrier_mask"])
        for key in OUTPUTS:
            out[key].append(result[key].numpy())
    return {key: np.concatenate(v) if v else np.zeros(0) for key, v in out.items()}


def evaluate(model: PairedMotionNet, items: list[Item], stats: dict) -> dict:
    """MAE and bias in label units next to the personal-mean and oracle-cadence baselines."""
    pred = predict(model, items)
    t, m, r, rm = _labels(items)
    metrics = {}
    for j, key in enumerate(TARGETS):
        sel = m[:, j]
        entry: dict = {"n": int(sel.sum()), "unit": UNITS[j]}
        if sel.any():
            y, error = t[sel, j], pred[key][sel] - t[sel, j]
            entry.update(mae=float(np.abs(error).mean()), bias=float(error.mean()))
            if stats["mean"][j] is not None:
                entry["mae_personal_mean"] = float(np.abs(stats["mean"][j] - y).mean())
            if stats["cadence_fit"][j] is not None:
                entry["mae_cadence_oracle"] = float(np.abs(np.polyval(stats["cadence_fit"][j], t[sel, 0]) - y).mean())
            if key == "step_hz":
                entry["mae_steps_per_min"] = entry["mae"] * 60
        metrics[key] = entry
    runner = {"n_runner": int((r & rm).sum()), "n_empty": int((~r & rm).sum())}
    if rm.any():
        says_runner = pred["runner_logit"][rm] > 0
        truth = r[rm]
        rates = [float(says_runner[truth].mean())] if truth.any() else []
        rates += [float((~says_runner[~truth]).mean())] if (~truth).any() else []
        runner["balanced_accuracy"] = float(np.mean(rates))
        runner["chance"] = 0.5
    metrics["runner_logit"] = runner
    return metrics


def leave_one_day_out(sessions: list[Session], days: list[str], hp: dict) -> list[dict]:
    folds = []
    for held in days:
        train_days = [d for d in days if d != held]
        train = select(sessions, set(train_days))
        test = select(sessions, {held}, evaluation=True)
        if any(s.day == held for s, _ in train) or any(s.day != held for s, _ in test):
            raise RuntimeError("held-out day leaked into training")
        model, stats, history = fit(train, **hp)
        folds.append({"held_out_day": held, "train_days": train_days, "train_windows": len(train),
                      "test_windows": len(test), "loss_first_epoch": history[0], "loss_last_epoch": history[-1],
                      "metrics": evaluate(model, test, stats)})
    return folds


def summarize(folds: list[dict]) -> dict:
    """Per head: mean over folds and how many folds beat each baseline (no pooled CI with few days)."""
    out = {}
    for key in TARGETS:
        entries = [f["metrics"][key] for f in folds if "mae" in f["metrics"][key]]
        row: dict = {"folds": len(entries), "unit": UNITS[TARGETS.index(key)]}
        for name in ("mae", "bias", "mae_personal_mean", "mae_cadence_oracle"):
            values = [e[name] for e in entries if name in e]
            if values:
                row[name] = float(np.mean(values))
        for base in ("mae_personal_mean", "mae_cadence_oracle"):
            paired = [e for e in entries if base in e]
            if paired:
                row[f"folds_better_than_{base[4:]}"] = sum(e["mae"] < e[base] for e in paired)
        out[key] = row
    accuracy = [f["metrics"]["runner_logit"]["balanced_accuracy"] for f in folds
                if "balanced_accuracy" in f["metrics"]["runner_logit"]]
    out["runner_logit"] = {"folds": len(accuracy), "balanced_accuracy": float(np.mean(accuracy)) if accuracy else None,
                           "chance": 0.5}
    return out


def _code_digests() -> dict[str, str]:
    files = (Path(model_module.__file__), Path(__file__))
    return {f.name: _digest(f) for f in files}


def save_checkpoint(path: str | Path, model: PairedMotionNet, meta: dict) -> Path:
    """Write once: never overwrites, and the file appears only when complete."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; checkpoints are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": FORMAT, "state_dict": model.state_dict(),
               "meta": json.loads(json.dumps(meta, allow_nan=False))}
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return path


def load_checkpoint(path: str | Path) -> tuple[PairedMotionNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    model = PairedMotionNet()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload["meta"]


def train(sessions: list[Session], errors: list[dict], *, out: Path | None = None, synthetic: bool = False,
          hp: dict | None = None) -> tuple[int, dict]:
    hp = {**DEFAULTS, **(hp or {})}
    gate = readiness(sessions, errors)
    report = {"derived": True, "synthetic": synthetic, "readiness": gate}
    if not gate["ready"]:
        return 2, {**report, "status": "REFUSED", "reasons": gate["reasons"]}
    if out is not None and Path(out).exists():
        raise FileExistsError(f"{out} exists; checkpoints are never overwritten")
    if out is not None and any(Path(out).resolve().is_relative_to(s.path.parent) for s in sessions):
        raise ValueError(f"{out}: checkpoints are kept outside recording folders")
    days = gate["eligible_days"]
    used = [s for s in sessions if s.day in days]
    folds = leave_one_day_out(used, days, hp)
    summary = summarize(folds)
    model, stats, history = fit(select(used, set(days)), **hp)
    status = ("Synthetic dry run: generated archives, says nothing about any athlete" if synthetic else
              f"Not validated: leave-one-day-out estimate on {len(days)} days of one athlete; "
              "uncertainty, repeatability and minimal detectable change are not established")
    report.update(status="TRAINED", validation_status=status, hyperparameters=hp, folds=folds,
                  cross_validation=summary,
                  final={"days": days, "train_windows": stats["windows"], "loss_first_epoch": history[0],
                         "loss_last_epoch": history[-1], "label_stats": stats})
    if out is not None:
        meta = {"model": "PairedMotionNet", "parameters": sum(p.numel() for p in model.parameters()),
                "inputs": "CSI amplitude [128,4,192] at 16 Hz with node and subcarrier masks",
                "outputs": list(OUTPUTS), "target_units": dict(zip(TARGETS, UNITS)), "synthetic": synthetic,
                "validation_status": status, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "torch_version": str(torch.__version__), "numpy_version": np.__version__, "hyperparameters": hp,
                "code_sha256": _code_digests(), "days": days, "label_stats": stats, "cross_validation": summary,
                "sessions": [{"session": s.session_id, "day": s.day, "activity": s.activity, "athlete": s.athlete,
                              "archive_sha256": s.sha256, "windows": len(s.used)} for s in used]}
        report["checkpoint"] = str(save_checkpoint(out, model, meta))
    return 0, report


def synthetic_archives(directory: str | Path, *, days: int = MIN_DAYS, seconds: int = 40, seed: int = 0) -> list[Path]:
    """Generated P1 archives in the harness layout: two runs and one empty belt per day.

    The signal-label relation is invented (modulation frequency = step_hz, depth sets
    vertical_excursion, trunk_deg follows the day), so a dry run tests plumbing, not learnability.
    """
    directory = Path(directory)
    rng = np.random.default_rng(seed)
    k = np.arange(CARRIERS)
    carriers = np.ones((NODES, CARRIERS), dtype=bool)
    carriers[:, list(NULL_CARRIERS)] = False
    profile = np.stack([12 + 4 * np.sin(2 * np.pi * k / 70 + n) for n in range(NODES)])
    phase = np.stack([2 * np.pi * k / 55 + 1.3 * n for n in range(NODES)])
    frames = seconds * RATE_HZ + 1
    t = (np.arange(frames) / RATE_HZ)[:, None, None]
    starts = np.arange(seconds - WINDOW // RATE_HZ + 1, dtype=np.int64) * RATE_HZ
    count = len(starts)
    base = datetime(2026, 1, 5, 12).timestamp()
    paths = []
    for d in range(days):
        for i, (activity, step, depth) in enumerate((("running", 2.6 + 0.1 * d, 1.0 + 0.2 * d),
                                                     ("running", 2.9 + 0.1 * d, 1.4 + 0.2 * d),
                                                     ("empty_belt", None, 0.0))):
            amplitude = profile[None] + 0.25 * rng.standard_normal((frames, NODES, CARRIERS))
            if step is None:
                amplitude += 0.3 * np.sin(2 * np.pi * 7.0 * t + phase)  # belt vibration, not gait
            else:
                amplitude += depth * (np.sin(2 * np.pi * step * t + phase) + 0.4 * np.sin(np.pi * step * t + phase / 2))
            amplitude = np.clip(amplitude, 0, None).astype(np.float32)
            amplitude[:, ~carriers] = 0
            targets = np.zeros((count, len(TARGETS)), dtype=np.float32)
            mask = np.zeros((count, len(TARGETS)), dtype=bool)
            if step is not None:
                targets[:] = (step, 0.04 + 0.02 * depth, 3.0 + 2.0 * d)
                mask[:] = True
            runner = mask[:, 0].copy()
            negative = np.full(count, step is None)
            session_id = f"SYNTHETIC_D{d + 1}_{i + 1}"
            folder = directory / session_id
            folder.mkdir(parents=True)
            np.savez_compressed(
                folder / ARCHIVE, derived=True, method_version=METHOD_VERSION, session_id=session_id,
                activity=activity, times_s=np.arange(frames, dtype=np.float64) / RATE_HZ,
                origin_s=base + d * 86400 + i * 900, window_starts=starts, amplitude=amplitude,
                node_mask=np.ones((frames, NODES), dtype=bool), subcarrier_mask=carriers,
                node_ids=np.arange(1, NODES + 1), camera=np.zeros((frames, 0)),
                camera_mask=np.zeros((frames, 0), dtype=bool), camera_names=np.array([], dtype=str),
                camera_units=np.array([], dtype=str), targets=targets, target_mask=mask,
                target_names=list(TARGETS), target_units=list(UNITS), negative_mask=negative,
                runner_target=runner, runner_mask=runner | negative, local_ok=np.ones(count, dtype=bool),
                coverage=np.ones(count), rate_hz=np.full((count, NODES), float(RATE_HZ)),
                loss_pct=np.zeros((count, NODES)), queue_p90_ms=np.zeros(NODES))
            paths.append(folder / ARCHIVE)
    return paths


def _text_report(report: dict) -> str:
    gate = report["readiness"]
    lines = [f"Training readiness: {'READY' if gate['ready'] else 'NOT READY'}"
             + (" (synthetic archives)" if report.get("synthetic") else ""),
             f"  rule: >= {MIN_DAYS} days, each with >= {MIN_DISJOINT} non-overlapping labelled movement "
             f"windows and >= {MIN_DISJOINT} empty-belt windows ({gate['rules']['window_s']:g} s)"]
    for day in gate["days"]:
        lines.append(f"  {day['day']}: sessions {', '.join(day['sessions'])} | movement {day['labelled_disjoint']} | "
                     f"empty belt {day['negative_disjoint']} | {'eligible' if day['eligible'] else 'not eligible'}")
    lines += [f"  error: {e['error']}" for e in gate["errors"]]
    lines += [f"  reason: {r}" for r in gate["reasons"]]
    if report.get("status") == "REFUSED":
        lines.append("Training refused.")
    if report.get("status") == "TRAINED":
        lines.append(report["validation_status"])
        for fold in report["folds"]:
            metrics = fold["metrics"]
            parts = [f"{key} MAE {m['mae']:.3g} {m['unit']} (mean {m.get('mae_personal_mean', float('nan')):.3g}"
                     + (f", cadence {m['mae_cadence_oracle']:.3g}" if "mae_cadence_oracle" in m else "") + ")"
                     for key, m in metrics.items() if key in TARGETS and "mae" in m]
            runner = metrics["runner_logit"].get("balanced_accuracy")
            parts.append(f"runner balanced acc {runner:.2f}" if runner is not None else "runner n/a")
            lines.append(f"  held out {fold['held_out_day']}: " + "; ".join(parts))
        if report.get("checkpoint"):
            lines.append(f"  checkpoint: {report['checkpoint']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pytorch_advanced_mode.training.paired_motion_train",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="P1 archives, session directories or a recordings root")
    parser.add_argument("--train", action="store_true", help="train when readiness passes (refused otherwise)")
    parser.add_argument("--synthetic", action="store_true", help="dry run on generated archives in a temporary folder")
    parser.add_argument("--out", type=Path, help="new checkpoint file (never overwritten)")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    for name, value in DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args(argv)
    if args.synthetic == bool(args.paths):
        parser.error("give archive paths, or --synthetic without paths")
    hp = {name: getattr(args, name) for name in DEFAULTS}
    with tempfile.TemporaryDirectory() as scratch:
        paths = synthetic_archives(scratch, seed=hp["seed"]) if args.synthetic else args.paths
        try:
            sessions, errors = load_sessions(paths)
        except FileNotFoundError as exc:
            parser.error(f"no such file or directory: {exc}")
        if args.train or args.synthetic:
            code, report = train(sessions, errors, out=args.out, synthetic=args.synthetic, hp=hp)
        else:
            gate = readiness(sessions, errors)
            code, report = (0 if gate["ready"] else 2), {"derived": True, "synthetic": False, "readiness": gate}
    print(json.dumps(report, allow_nan=False) if args.json else _text_report(report))
    return code


if __name__ == "__main__":
    sys.exit(main())
