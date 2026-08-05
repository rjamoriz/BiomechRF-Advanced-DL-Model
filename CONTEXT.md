# CONTEXT.md — Engineering Context for `pytorch_advanced_mode`

**Purpose of this file**: persistent, professional software-engineering context for this
subproject, so that any future session (this assistant or another engineer) can resume
work without re-deriving decisions, re-discovering bugs, or re-reading the whole codebase.
Update this file at the end of any session that changes architecture, fixes a non-obvious
bug, or makes a decision that isn't self-evident from the code.

**Last updated**: 2026-08-05
**Status**: 34/34 tests passing. Real forward+backward passes verified. Not yet fit on
real recorded athlete sessions (no hardware data collected yet in this workspace).
**Total code size**: ~3,280 lines of Python across `models/`, `training/`, `acquisition/`,
`preprocessing/`, `data/`, `evaluation/`, `tests/`.

---

## 1. What this project is

Part of the `ruvnet/RuView` repository ([SPECIFICATIONS.md](../SPECIFICATIONS.md), §17–§22
"Biomechanic RF"). Four ESP32-S3 nodes stream WiFi Channel State Information (CSI) around
a runner; this subdirectory implements the **product-specific PyTorch model** that turns
that raw RF into:

1. gait metrics (cadence, gait-cycle phase, stance/flight probability);
2. a probabilistic 3D **RF-estimated skeleton** (17 keypoints, COCO order);
3. **biomechanical proxies** (joint-angle curves, left/right asymmetry, loading proxies);
4. a per-athlete **longitudinal baseline** and deviation-from-baseline tracking;
5. **injury-risk trends** (not a single undefined "injury probability" — per-target,
   per-horizon hazard estimates).

This is **not a medical device** and must never claim diagnosis, guaranteed prevention, or
exact injury prediction (SPECIFICATIONS.md §2.1, §27). Always use: "RF-estimated
skeleton", "biomechanical proxy", "joint-motion estimate", "loading proxy", "injury-risk
trend", "deviation from personal baseline", "model confidence", "signal confidence".

### Why this directory is named `pytorch_advanced_mode` (underscored)
The user originally asked for "pytorch advanced mode" (with spaces). A directory name
with spaces cannot be `import`ed as a Python package without hacks, so it was created as
`pytorch_advanced_mode` instead. This was flagged to the user; no objection received, so
it stands. If literally-spaced naming is ever needed for non-code purposes, duplicate,
don't rename (renaming breaks all the `from ..module import ...` relative imports).

---

## 2. Architecture at a glance

```text
Real capture:
  ESP32-S3 x4  --UDP/ADR-018-->  acquisition/udp_capture.py  --> node_<id>.csi.jsonl
                                                                        |
                                                                        v
                                          acquisition/session_loader.py::load_session()
                                          (time-aligns 4 nodes onto one grid, §18 rule:
                                           never interpolate gaps -> node_mask=False)
                                                                        |
                                                                        v
                                     training/dataset.py::RealCsiSessionDataset
                                          (cuts into overlapping windows)
                                                                        |
Synthetic (no hardware):                                               |
  data/synthetic.py::generate_synthetic_batch()                        |
                                                                        v
                                              === §17.1 tensor contract ===
                                     raw_iq [B,T,4,S,2], node_mask, subcarrier_mask,
                                     node_geometry [4,6], treadmill [B,T,2]
                                                                        |
                                                                        v
                                            models/biomech_rf_net.py::BiomechRfNet
              preprocessing/csi_preprocessing.py (amplitude/phase/normalize)
                            |
              models/csi_encoder.py (per-node shared encoder)
                            |
              models/cross_node_attention.py (fuse 4 nodes, geometry-biased)
                            |
              models/temporal_backbone.py (Transformer over time)
                            |
              models/heads.py (9 task heads: activity, cadence, gait_phase,
                                stance_flight, lr_phase, pose, asymmetry,
                                fatigue_drift, model_confidence/uncertainty)
                            |
                            v
              === outputs dict, matches §17.1 + extras ===
                            |
              models/kinematics.py (joint angles, pelvis frame, displacement --
                                     operates on `keypoints` output, or on paired
                                     ground-truth keypoints for loss computation)
                            |
              models/baseline.py (per-athlete Welford baseline + deviation)
                            |
              models/injury_risk.py (discrete-time hazard model, NOT wired to
                                      train.py yet -- see "Open items" below)
```

### Training-time architecture (`training/`)
```text
training/train.py            CLI entrypoint: --stage, --data-source, --epochs,
                              --load-checkpoint, --save-checkpoint
    |
    +-- stage == "transfer_pretrain":
    |       training/contrastive.py: augment_csi_batch() x2 -> BiomechRfNet.encode_context()
    |       -> masked_mean_pool() -> nt_xent_loss()  [self-supervised, NO labels needed,
    |                                                  only touches encoder+attn+backbone]
    |
    +-- stage == anything else (supervised):
            training/losses.py: STAGE_LOSS_KEYS[stage] -> compute_losses() -> total_loss()
            (each stage activates a growing subset of loss terms, per §17.2 progression)
```

---

## 3. Directory / file map (what lives where and why)

| Path | Purpose |
|---|---|
| `README.md` | User-facing quick start, tensor contract, training-order docs. Read this first for "how do I run X". |
| `CONTEXT.md` | **This file.** Engineering context, decisions, bug history, open items. |
| `config/model.yaml` | Single source of truth for architecture dims + training hyperparameters + stage list. |
| `pytest.ini` | Scoped so `pytest` works standalone in this dir (repo root has an unrelated 100%-coverage pytest-cov config that would otherwise interfere). |
| `requirements.txt` | `torch`, `numpy`, `pyyaml`, `pytest`. |
| `checkpoints/` | Saved `state_dict` + stage + config from `train.py --save-checkpoint`. Currently only `.gitkeep`. |
| `data/schema.py` | Plain dataclasses: `NodeGeometry`, `CsiFrame`, `SessionMetadata`, `TrainingExposure`, `InjuryEvent`. Mirrors SPECIFICATIONS.md §13/§14/§22. |
| `data/synthetic.py` | `generate_synthetic_batch()` — deterministic (seeded) fake 4-node CSI for architecture dev without hardware. |
| `acquisition/udp_capture.py` | **Real capture.** Raw UDP listener + ADR-018 binary decoder, byte-verified against `firmware/esp32-csi-node/main/csi_collector.c` and `v2/crates/wifi-densepose-hardware/src/esp32_parser.rs`. Writes `node_<id>.csi.jsonl`. |
| `acquisition/session_loader.py` | `load_session()` — reads a session directory's `.csi.jsonl` files + `node_geometry.yaml` + `session_metadata.yaml` + optional `keypoints.jsonl`, time-aligns all 4 nodes onto one grid, returns dense numpy arrays (`LoadedSession`). |
| `preprocessing/csi_preprocessing.py` | `iq_to_amplitude_phase`, `unwrap_phase`, `hampel_filter`, `normalize_per_node`, `quality_score`. Implements SPECIFICATIONS.md §18 pipeline, in PyTorch (batchable/GPU-ready). |
| `models/csi_encoder.py` | `CsiEncoder` — 3-branch (amplitude/phase/quality) 1D-conv encoder, shared across all 4 nodes. |
| `models/cross_node_attention.py` | `CrossNodeAttention` — fuses 4 per-node embeddings into 1 scene embedding per timestep, biased by `node_geometry`. |
| `models/temporal_backbone.py` | `TemporalGaitTransformer` — standard `nn.TransformerEncoder` + sinusoidal positional encoding. |
| `models/heads.py` | 9 task heads (see diagram above). Kept as separate small MLPs (not one monolithic output layer) specifically so `STAGE_LOSS_KEYS` can freeze/loss-weight them independently per §17.2. |
| `models/biomech_rf_net.py` | `BiomechRfNet` — assembles everything above. **Key method**: `encode_context(batch) -> (context, key_padding_mask)` is the shared path used by both `forward()` (task heads) and contrastive pretraining (no heads). Do not let these two paths diverge — always route new "encoder-only" logic through `encode_context`. |
| `models/kinematics.py` | 3D body coordinate system: COCO-17 keypoint order, pelvis-attached body frame, joint-angle math, displacement/velocity. **No PyTorch model params** — pure geometric functions on tensors. See §5 below for full explanation. |
| `models/baseline.py` | `AthleteBaselineTracker` — Welford's online mean/variance per metric per athlete, 7d/28d deviation reports. Pure Python, no torch dependency (operates on session-level scalars, not tensors). |
| `models/injury_risk.py` | `InjuryRiskModel` — GRU over `[B, weeks, F]` weekly features, one hazard head per (target × horizon) pair. **Not yet wired into `train.py`** — see Open Items. |
| `training/dataset.py` | `SyntheticCsiWindowDataset`, `RealCsiSessionDataset`, `build_dataset()` (single entrypoint switched by `--data-source`). |
| `training/contrastive.py` | Self-supervised pretraining: `augment_csi_batch`, `masked_mean_pool`, `nt_xent_loss` (SimCLR-style). |
| `training/losses.py` | `STAGE_LOSS_KEYS` (stage -> active loss-term names) + `compute_losses()` + `total_loss()`. |
| `training/train.py` | CLI + `train()` orchestration + `save_checkpoint`/`load_checkpoint`. |
| `evaluation/metrics.py` | `cadence_mae`, `gait_phase_circular_error_rad`, `pck_at_threshold`, `calibration_gap`. Not yet wired into an automated eval script — call manually or from a notebook against held-out data. |
| `scripts/quick_test.py` | End-to-end smoke test: synthetic data → model → baseline tracker → injury-risk report. Good first thing to run after any change. |
| `tests/` | 34 tests total, see §6 below. |

---

## 4. Real-data wire format (verified against firmware, not guessed)

**ADR-018 binary frame** (UDP), confirmed byte-for-byte against
`firmware/esp32-csi-node/main/csi_collector.c::csi_serialize_frame` (encoder) and
`v2/crates/wifi-densepose-hardware/src/esp32_parser.rs::Esp32CsiParser` (Rust reference
decoder):

```text
Offset  Size  Field
0       4     Magic 0xC5110001 (little-endian)
4       1     Node ID
5       1     Number of antennas
6       2     Number of subcarriers (LE u16)
8       4     Frequency MHz (LE u32)
12      4     Sequence number (LE u32)
16      1     RSSI dBm (signed i8)
17      1     Noise floor dBm (signed i8)
18      2     PPDU type + flags (ADR-110; not "reserved" on newer firmware)
20      N*2   I/Q pairs, 2 signed bytes each (I then Q), antenna-major layout
```

Sibling packet magics multiplexed on the same UDP port (skip, don't error):
`0xC5110002`..`0xC5110007` (ADR-039 vitals, ADR-069 feature vector, ADR-063 fused vitals,
ADR-039 compressed CSI, ADR-081 feature state, ADR-095 temporal classification).

**Important finding**: the RuView sensing-server's `/api/v1/recording/*` REST endpoints
(`v2/crates/wifi-densepose-sensing-server/src/recording.rs`) write a *different*, simpler
JSONL schema (`{timestamp, subcarriers, rssi, noise_floor, features}`, no `node_id`!), AND
`maybe_record_frame()` is not called from anywhere in `main.rs` as of this writing — i.e.
that recording pipeline is defined but **not wired up**. Do not build real-data ingestion
around it. `acquisition/udp_capture.py` bypasses it entirely by decoding the raw wire
format directly, which is more reliable and independent of that server's state.

**Canonical decoded-frame JSON** (per node, written by `udp_capture.py`, one line per
frame): `session_id`, `host_received_ns`, `node_id`, `sequence`, `frequency_mhz`,
`rssi_dbm`, `noise_floor_dbm`, `antenna_count`, `subcarrier_count`, `i` (list[int]),
`q` (list[int]). Amplitude/phase are deliberately NOT precomputed here — they're derived
downstream in `preprocessing/csi_preprocessing.py` from raw `i`/`q`, so raw bytes stay the
single source of truth (SPECIFICATIONS.md §18.1).

### Session directory layout expected by `RealCsiSessionDataset`
```text
data/recordings/
├── node_geometry.yaml            # shared across sessions, see schema below
└── <session_id>/
    ├── node_1.csi.jsonl
    ├── node_2.csi.jsonl
    ├── node_3.csi.jsonl
    ├── node_4.csi.jsonl
    ├── session_metadata.yaml      # optional: {protocol: {speed_kph, gradient_percent}}
    └── keypoints.jsonl            # optional, for supervised fine-tuning: paired 3D labels
```

`node_geometry.yaml` schema:
```yaml
nodes:
  - node_id: 1
    x_m: 0.0
    y_m: 0.0
    z_m: 1.2
    yaw_deg: 0.0
    pitch_deg: 0.0
  # ... nodes 2, 3, 4
```

`keypoints.jsonl` schema (one line per reference-system frame):
```json
{"host_received_ns": 1234567890, "keypoints": [[x,y,z], ...17 entries, COCO order...]}
```

---

## 5. The 3D body coordinate system (`models/kinematics.py`)

This directly answers "introduce a coordinate system x,y,z in the body position to
calculate displacement of the articulations":

- **World frame**: from `NodeGeometry` (§6 of spec) — X/Y horizontal room axes, Z
  vertical. Raw model `keypoints` output lives in this frame.
- **COCO-17 keypoint order** (`KEYPOINT_NAMES`/`KEYPOINT_INDEX`): standard
  nose/eyes/ears/shoulders/elbows/wrists/hips/knees/ankles ordering. The model's
  `PoseHead` doesn't inherently know this order — it only becomes true if training labels
  (`keypoints.jsonl`) are supplied in this exact order. **This is a supervision
  convention, not something enforced by the architecture.**
- **Pelvis-attached body frame** (`build_pelvis_frame`, `world_to_pelvis_frame`):
  - origin = midpoint of left/right hip keypoints;
  - local X (mediolateral) = unit vector from right hip → left hip, projected onto the
    horizontal plane;
  - local Y (anteroposterior/"forward") = `cross(Z_world, X_local)` (right-handed);
  - local Z (vertical) = world Z (no trunk-tilt correction in this frame — by design,
    kept simple; a future iteration could add trunk-tilt-relative Z if validated).
  - This yaws with the runner's heading each timestep, so lateral sway / vertical
    oscillation are athlete-relative, not dependent on which of the 4 fixed nodes they
    happen to face that day.
- **Joint angles** (`joint_angle_deg`, `knee_flexion_angle_deg`, `hip_flexion_proxy_deg`):
  plain 3-point vector angles — **frame-independent** (same result in world or pelvis
  frame), so these don't need `world_to_pelvis_frame` at all. Documented as "technical"
  angles (§19.4), explicitly NOT validated clinical/anatomical angles.
- **Displacement/velocity** (`finite_difference_derivative`, `vertical_oscillation`,
  `left_right_asymmetry`): central-difference derivatives; `vertical_oscillation` is
  peak-to-peak pelvis height (§19.2's "vertical oscillation proxy").

All of the above is verified against hand-computable geometry in
`tests/test_kinematics.py` (e.g. a synthetic 90° knee bend really returns `90.0 ± 0.05`
degrees; a mediolateral hip vector rotated 90° in world space correctly rotates the
pelvis frame's heading by 90°).

`training/losses.py`'s `joint_angles` loss term calls `knee_flexion_angle_deg` and
`hip_flexion_proxy_deg` on both predicted and target keypoints and compares in degrees,
scaled by `0.01` so it doesn't dwarf the metre-scale `pose` (raw XYZ) loss when both are
active in the same stage.

---

## 6. Test coverage (34 tests, all passing as of last run)

| File | Count | What it actually verifies |
|---|---|---|
| `tests/test_model_shapes.py` | 7 | §17.1 tensor-contract shapes, gradients flow end-to-end, missing-node robustness, baseline min-session gating, injury-risk report shape. |
| `tests/test_kinematics.py` | 11 | Hand-computable geometry: 180°/90° joint angles, pelvis-frame axis directions and heading rotation, translation removal, vertical-oscillation peak-to-peak, left/right asymmetry zero-when-identical, finite-difference velocity matches constant-velocity ground truth. |
| `tests/test_udp_capture.py` | 6 | ADR-018 decoder round-trips hand-built frames matching the *real* firmware byte layout; rejects bad magic, truncated payloads, zero-antenna frames; skips known sibling packet magics; handles multi-antenna layout. |
| `tests/test_real_dataset.py` | 4 | `load_session()` shapes/masks on on-disk JSONL fixtures; missing-node frames correctly marked absent (not interpolated); `RealCsiSessionDataset` produces tensor-contract-matching windows; a full `BiomechRfNet` forward pass on real-formatted data. |
| `tests/test_train_pipeline.py` | 6 | `transfer_pretrain` runs + saves checkpoint; `load_checkpoint` actually transfers weights (compares tensors, not just "no exception"); synthetic supervised stage runs; **real data + keypoints.jsonl** exercises the `pose`/`joint_angles` loss path; a stage with zero task labels still trains via the `quality`/`model_confidence` self-supervised signal instead of crashing; the `total_loss` empty-loss-dict guard raises `ValueError` when truly nothing is active. |

Run: `cd pytorch_advanced_mode && pytest -q` (uses the local `pytest.ini`, which
deliberately does NOT inherit the repo root's unrelated 100%-coverage pytest-cov config).

---

## 7. Bug history (fixed during development — useful context, don't reintroduce)

1. **`Path.stem` double-suffix bug** (`acquisition/session_loader.py`): `Path("node_1.csi.jsonl").stem` == `"node_1.csi"` (only strips the *last* suffix), so `int(stem.split("_")[1])` crashed on `"1.csi"`. Fixed with `path.name.removesuffix(".csi.jsonl")`.
2. **`torch.any(dim=(tuple))` unsupported** on this environment's torch build (2.0.1): `training/dataset.py`'s `keypoints_valid` computation used `.any(dim=(-1,-2))`; replaced with two chained `.any(dim=-1)` calls.
3. **`quality` loss term was a permanent, gradient-free no-op** (`training/losses.py`): originally `F.mse_loss(outputs["quality_score"], outputs["quality_score"].detach())`. `quality_score` is a pure function of boolean masks (see `preprocessing/csi_preprocessing.py::quality_score`) with **no trainable parameters at all** — this loss was always exactly `0.0` and, worse, had no `grad_fn`, which crashed `backward()` on any stage where it ended up being the *only* active loss term (discovered via the real-data `keypoints` stage test, where synthetic-only targets like `cadence_spm_target` don't exist). **Fixed** to train the real `model_confidence` head (from `UncertaintyHead`) against `quality_score.detach()` instead — now it's a meaningful self-supervised regularizer with a real gradient path, and it also means every stage can train usefully even before task-specific labels exist.
4. **`RealCsiSessionDataset` never passed `keypoints_path` to `load_session()`**: even when a `keypoints.jsonl` existed on disk right next to the CSI files, it was silently never loaded because the caller didn't forward the (optional, defaulted-to-`None`) parameter. Fixed by defaulting `keypoints_path` inside `load_session()` itself to `session_dir / "keypoints.jsonl"` when not explicitly given (matching the existing pattern for `node_geometry_path`/`session_metadata_path`).
5. **User's in-progress `RealCsiWindowDataset`/`train_real_data` draft** (previously at the bottom of `train.py`) referenced an undefined `np` (numpy never imported), assumed a `.npz`-based schema incompatible with the real ADR-018/jsonl pipeline, and duplicated the entire training loop. Replaced entirely with the `RealCsiSessionDataset` + `build_dataset()` + unified `train()` design described above.

---

## 8. Design decisions log

| Decision | Rationale |
|---|---|
| Underscored directory name (`pytorch_advanced_mode`) instead of literal spaces | Python can't `import` a package with spaces in its path without workarounds. |
| Separate small MLP per task head instead of one big output layer | Lets `STAGE_LOSS_KEYS` activate/deactivate individual heads' losses per the required §17.2 training progression without architectural changes. |
| `BiomechRfNet.encode_context()` extracted as its own method | Contrastive pretraining needs the encoder/attention/backbone path with **no** task heads attached; keeping one shared method means `forward()` and pretraining can never silently diverge. |
| Real capture bypasses the RuView sensing-server's recording API | That API's `maybe_record_frame()` is defined but not called anywhere in `main.rs` (see Bug History context above, item under §4) — building on it would be building on dead code. Direct raw-UDP decode is simpler and independently verifiable against the firmware source. |
| Pelvis frame only corrects for yaw (not trunk tilt/roll) | Simpler, still solves the "which way is the runner facing the 4 fixed nodes" problem, which is the main practical issue on a treadmill. Full 6-DOF trunk-relative (ISB-style) frames are a valid future enhancement once validated against a real reference system. |
| `joint_angles` loss scaled by `0.01` | Keeps degree-scale angle error from dominating the metre-scale XYZ `pose` loss when both terms are active together. Not empirically tuned yet — revisit once real labeled data exists. |
| Local `pytest.ini` in this subdirectory | The RuView repo root's `pyproject.toml` configures `pytest-cov` with a 100%-coverage gate meant for the main `biomech_rf`/`v1`/`v2` codebases; this scaffold is intentionally exempted rather than fighting that config. |

---

## 9. Open items / next steps (prioritized)

1. **No real hardware data has been captured or trained on yet in this workspace.**
   Everything is verified against synthetic data and on-disk fixtures that mimic the real
   file formats — not against actual ESP32 nodes. First real next step: run
   `acquisition/udp_capture.py` against live nodes and confirm the byte format
   assumptions hold on real traffic (there could be firmware-version drift from what
   `csi_collector.c` currently shows).
2. **No labeling pipeline for cadence/gait-phase/activity ground truth on real sessions.**
   `RealCsiSessionDataset` only produces `keypoints_target` (from optional
   `keypoints.jsonl`). Options to unblock other stages on real data: a reference
   foot-pod/IMU log, manual video annotation, or peak-detection on paired keypoints once
   those exist (derive cadence/gait-phase from keypoint vertical-oscillation cycles).
3. **`InjuryRiskModel` (models/injury_risk.py) is not wired into `train.py` at all yet.**
   Needs a bridge: `models/baseline.py` deviation reports + `data/schema.py`'s
   `TrainingExposure`/`InjuryEvent` records → assembled into the `[B, weeks, F]` tensor
   the model expects. This is explicitly a multi-week aggregation step, different in
   character from the per-timestep training loop `train.py` currently runs — probably
   wants its own script (e.g. `training/train_injury_risk.py`) rather than another
   `--stage` in the existing per-window loop.
4. **`evaluation/metrics.py` isn't wired into an automated held-out eval script.** Fine for
   now (called manually / from a notebook), but before any real accuracy claim, needs a
   proper athlete-aware / day-aware held-out split per SPECIFICATIONS.md §15.2 and §23.
5. **Cross-node time sync** currently uses host-received wall-clock time
   (`host_received_ns`), consistent with the spec's own `"device_time_ns": null`
   placeholder (§13.2) — fine for now, but revisit if the mesh timesync ADRs
   (`c6_timesync`/`c6_sync_espnow`) get validated for this specific 4-node deployment.
6. **`joint_angles` loss weight (`0.01`) and contrastive-pretraining hyperparameters**
   (`noise_std=0.05`, `max_time_shift=4`, `subcarrier_dropout_p=0.1`, `temperature=0.1`
   in `training/contrastive.py`) are reasonable defaults, not tuned against real data.

---

## 10. Quick reference commands

```bash
cd pytorch_advanced_mode

# Smoke test (no hardware, ~seconds)
python scripts/quick_test.py

# Full test suite
pytest -q

# Capture real CSI from 4 nodes (run once hardware is powered/provisioned)
python -m pytorch_advanced_mode.acquisition.udp_capture \
    --session-id 2026-08-05_RUBEN_RUN_10KPH_001 --duration-s 300 \
    --out-dir data/recordings

# Self-supervised pretraining on unlabeled real sessions
python training/train.py --stage transfer_pretrain --data-source real \
    --sessions-dir data/recordings/<session_a> data/recordings/<session_b> \
    --epochs 10 --save-checkpoint checkpoints/pretrained_encoder.pt

# Supervised fine-tune from a pretrained checkpoint
python training/train.py --stage keypoints --data-source real \
    --sessions-dir data/recordings/<session_c> \
    --load-checkpoint checkpoints/pretrained_encoder.pt \
    --epochs 10 --save-checkpoint checkpoints/stage_keypoints.pt

# Architecture iteration without any hardware
python training/train.py --stage cadence --epochs 5
```

---

## 11. How to keep this file useful

Update this file (not just README.md) whenever you:
- add/remove/rename a module and its role isn't obvious from its filename;
- fix a bug that could plausibly recur (add to §7 with root cause, not just "fixed X");
- make an architectural or naming decision with real tradeoffs (add to §8);
- discover something about the real firmware/wire format/server behavior that
  contradicts or refines what's written in SPECIFICATIONS.md (note it here AND consider
  whether SPECIFICATIONS.md itself needs a correction);
- close or add an item in §9 Open items.

Keep README.md focused on "how do I use this" for a newcomer; keep this file focused on
"why is it built this way, what's already been tried/fixed, what's left" for continuity.
