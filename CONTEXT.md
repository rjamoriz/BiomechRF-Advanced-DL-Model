# CONTEXT.md — Engineering Context for `pytorch_advanced_mode`

**Purpose of this file**: persistent, professional software-engineering context for this
subproject, so that any future session (this assistant or another engineer) can resume
work without re-deriving decisions, re-discovering bugs, or re-reading the whole codebase.
Update this file at the end of any session that changes architecture, fixes a non-obvious
bug, or makes a decision that isn't self-evident from the code.

**Last updated**: 2026-08-05 (packaging/repo-extraction fix — see §0 and §7 item 6)
**Status**: 34/34 tests passing. Real forward+backward passes verified. Not yet fit on
real recorded athlete sessions (no hardware data collected yet in this workspace).
**Total code size**: ~3,280 lines of Python across `models/`, `training/`, `acquisition/`,
`preprocessing/`, `data/`, `evaluation/`, `tests/`.
**Repo**: now standalone at `github.com/rjamoriz/BiomechRF-Advanced-DL-Model` (was
previously a subdirectory of `ruvnet/RuView`; see §0).

---

## 0. Repo history: extracted from `ruvnet/RuView` into its own repo

This project (`pytorch_advanced_mode/`) was originally built as a subdirectory inside
`ruvnet/RuView` (see §1). On 2026-08-05 it was extracted into its own repo,
`github.com/rjamoriz/BiomechRF-Advanced-DL-Model`, because:

- that target repo's own description ("BiomechRF Advanced DL Model, Pytorch development")
  matched only this subdirectory, not the rest of the 1,082-commit, 185MB `RuView`
  monorepo (Rust workspaces, firmware, `node_modules`, compiled binaries — none of it ours
  or relevant to this DL model);
- the user was explicitly asked and chose "just pytorch_advanced_mode/ as the repo root"
  over mirroring the entire upstream repo.

**How it was done**: `pytorch_advanced_mode/` was `git init`'d as a brand-new repository
(fresh history, not a subtree-split or filtered mirror of RuView's commit history — RuView's
commit history for this code was not preserved, since it was young/scaffold-stage code and
a clean start was judged more valuable than preserving a handful of internal iteration
commits). One initial commit with all 39 files, pushed to
`https://github.com/rjamoriz/BiomechRF-Advanced-DL-Model.git` on the `main` branch.

**A real bug was caught during this extraction** (documented fully in §7 item 6): the
package only worked before because a `sys.path` hack assumed the *enclosing* folder name
matched the package name (true when nested inside `RuView/`, false for a fresh clone of a
repo named `BiomechRF-Advanced-DL-Model`). Fixed by moving to a standard `src/` package
layout with an explicit `pyproject.toml`, verified via a clean `git clone` + `pip install
-e .` + full test suite in `/tmp`. **The directory structure described in §3 below reflects
the POST-fix layout** — if you see references elsewhere (e.g. old chat history) to
`pytorch_advanced_mode/models/...` at the repo root without a `src/` prefix, that's the
pre-extraction layout; it no longer exists.

---

## 1. What this project is

Originally built inside the `ruvnet/RuView` repository (see its `SPECIFICATIONS.md`,
§17–§22, "Biomechanic RF" product spec — that file lives in the upstream repo, not here;
see §0 above). Four ESP32-S3 nodes stream WiFi Channel State Information (CSI) around
a runner; this repo implements the **product-specific PyTorch model** that turns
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

### Why this package is named `pytorch_advanced_mode` (underscored)
The user originally asked for "pytorch advanced mode" (with spaces). A directory/package
name with spaces cannot be `import`ed as a Python package without hacks, so it was created
as `pytorch_advanced_mode` instead. This was flagged to the user; no objection received, so
it stands. The package now lives at `src/pytorch_advanced_mode/` (see §0) and is installed
via `pyproject.toml`'s `[project] name = "pytorch_advanced_mode"` — the exact directory
name on disk no longer matters for importability (only the `pyproject.toml` declaration
does), which is a deliberate improvement over the original directory-name-dependent setup.

---

## 2. Architecture at a glance

> All module paths below (`acquisition/...`, `models/...`, `training/...`) are relative
> to `src/pytorch_advanced_mode/` (see §0/§3) — omitted here for readability.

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

Root-level files/dirs (repo root = where `pyproject.toml` lives):

| Path | Purpose |
|---|---|
| `README.md` | User-facing quick start, tensor contract, training-order docs. Read this first for "how do I run X". |
| `CONTEXT.md` | **This file.** Engineering context, decisions, bug history, open items. |
| `pyproject.toml` | Package metadata (`name = "pytorch_advanced_mode"`), dependencies (torch/numpy<2.0/pyyaml), `[project.scripts]` entry point (`biomech-train`), pytest config. **Install with `pip install -e .`** — this is what makes the package importable, replacing the old directory-name-dependent `sys.path` hack (see §0, §7 item 6). |
| `requirements.txt` | Pinned deps mirror of `pyproject.toml`, for contexts that want a plain `pip install -r requirements.txt` without installing this package itself. |
| `checkpoints/` | Saved `state_dict` + stage + config from `train.py --save-checkpoint`. Currently only `.gitkeep`; `.pt`/`.pth`/`.ckpt` payloads are git-ignored. |
| `scripts/quick_test.py` | End-to-end smoke test: synthetic data → model → baseline tracker → injury-risk report. Good first thing to run after any change. Requires `pip install -e .` first (no more sys.path hack). |
| `tests/` | 34 tests total, see §6 below. Import the installed package directly (`from pytorch_advanced_mode.xxx import yyy`) — no per-test path setup needed. |

Package contents, all under `src/pytorch_advanced_mode/`:

| Path (relative to `src/pytorch_advanced_mode/`) | Purpose |
|---|---|
| `config/model.yaml` | Single source of truth for architecture dims + training hyperparameters + stage list. |
| `data/schema.py` | Plain dataclasses: `NodeGeometry`, `CsiFrame`, `SessionMetadata`, `TrainingExposure`, `InjuryEvent`. Mirrors SPECIFICATIONS.md §13/§14/§22. |
| `data/synthetic.py` | `generate_synthetic_batch()` — deterministic (seeded) fake 4-node CSI for architecture dev without hardware. |
| `acquisition/udp_capture.py` | **Real capture.** Raw UDP listener + ADR-018 binary decoder, byte-verified against `firmware/esp32-csi-node/main/csi_collector.c` and `v2/crates/wifi-densepose-hardware/src/esp32_parser.rs` (both in the upstream `ruvnet/RuView` repo, see §0). Writes `node_<id>.csi.jsonl`. |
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
| `training/train.py` | CLI + `train()` orchestration + `save_checkpoint`/`load_checkpoint`. Exposed as the `biomech-train` console script (see `pyproject.toml`'s `[project.scripts]`). |
| `evaluation/metrics.py` | `cadence_mae`, `gait_phase_circular_error_rad`, `pck_at_threshold`, `calibration_gap`. Not yet wired into an automated eval script — call manually or from a notebook against held-out data. |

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
6. **Directory-name-dependent `sys.path` hacks broke on a fresh clone of the extracted repo** (discovered during the `ruvnet/RuView` → standalone-repo extraction, §0): `conftest.py`, `scripts/quick_test.py`, and `training/train.py` each did `sys.path.insert(0, str(Path(__file__).resolve().parents[N]))` to make `import pytorch_advanced_mode` work — but this only worked because the *enclosing* directory (`RuView/`) happened to contain a subfolder literally named `pytorch_advanced_mode`. A `git clone` of the new standalone repo produces a folder named after the **repo** (`BiomechRF-Advanced-DL-Model`), which broke every one of those hacks with `ModuleNotFoundError: No module named 'pytorch_advanced_mode'`. Caught by actually cloning the freshly-pushed repo into `/tmp` and running the test suite there — don't skip this verification step after any repo-structure change. **Fixed** by moving to a standard `src/pytorch_advanced_mode/` layout with an explicit `pyproject.toml` (`[project] name = "pytorch_advanced_mode"`, `[tool.setuptools.packages.find] where = ["src"]`) and requiring `pip install -e .`; deleted `conftest.py` and all manual `sys.path.insert` calls entirely — Python's normal import resolution now handles it regardless of the clone directory's name.
7. **`pip install -e .` silently upgraded NumPy to 2.x and broke the shared environment's `torch==2.0.1`** (`"Failed to initialize NumPy: _ARRAY_API not found"`): the original `pyproject.toml` had an unpinned `numpy>=1.24`, so pip resolved to whatever the latest NumPy was (2.4.6 at the time), which is ABI-incompatible with `torch<2.1`. This is a **shared, multi-project conda environment** with many other packages (pennylane, qiskit-ibmq-provider, dwave-gate, ...) that already have **mutually unsatisfiable** numpy constraints among themselves (e.g. `pennylane==0.30.0` wants `numpy<1.24` while `dwave-gate==0.3.4` wants `numpy>=1.24.4` — provably impossible to satisfy both). Rather than trying to solve that pre-existing, unrelated conflict, the fix was scoped narrowly: restored `numpy==1.26.4` (latest 1.x, satisfies torch's ABI requirement) in the shared environment, and pinned `numpy>=1.24,<2.0` in this project's own `pyproject.toml`/`requirements.txt` so installing *this* package can't repeat the mistake for anyone else.

---

## 8. Design decisions log

| Decision | Rationale |
|---|---|
| Underscored package name (`pytorch_advanced_mode`) instead of literal spaces | Python can't `import` a package with spaces in its path without workarounds. |
| Separate small MLP per task head instead of one big output layer | Lets `STAGE_LOSS_KEYS` activate/deactivate individual heads' losses per the required §17.2 training progression without architectural changes. |
| `BiomechRfNet.encode_context()` extracted as its own method | Contrastive pretraining needs the encoder/attention/backbone path with **no** task heads attached; keeping one shared method means `forward()` and pretraining can never silently diverge. |
| Real capture bypasses the RuView sensing-server's recording API | That API's `maybe_record_frame()` is defined but not called anywhere in `main.rs` (see §4) — building on it would be building on dead code. Direct raw-UDP decode is simpler and independently verifiable against the firmware source. |
| Pelvis frame only corrects for yaw (not trunk tilt/roll) | Simpler, still solves the "which way is the runner facing the 4 fixed nodes" problem, which is the main practical issue on a treadmill. Full 6-DOF trunk-relative (ISB-style) frames are a valid future enhancement once validated against a real reference system. |
| `joint_angles` loss scaled by `0.01` | Keeps degree-scale angle error from dominating the metre-scale XYZ `pose` loss when both terms are active together. Not empirically tuned yet — revisit once real labeled data exists. |
| `src/pytorch_advanced_mode/` layout + `pyproject.toml`, instead of a flat repo-root package + `pytest.ini` | The flat layout's importability depended on the enclosing directory's name (see §7 item 6) — broke immediately on a fresh clone of the extracted repo. `src/` layout + explicit package metadata is the standard, directory-name-independent fix; also let the old repo-root `pytest.ini` (whose only job was dodging the RuView monorepo's unrelated 100%-coverage pytest-cov config, which no longer exists in this standalone repo) be replaced by `pyproject.toml`'s `[tool.pytest.ini_options]`. |
| `numpy>=1.24,<2.0` pin | NumPy 2.x breaks `torch<2.1`'s C ABI. See §7 item 7. |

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
6. **Upstream alignment (2026-10-19, see `CURRENT_STATE.md` §25 in the RuView workspace).**
   `udp_capture.py` now records ADR-110 `ppdu_type`/`flags` (incl. `sync_valid`) and writes
   sync packets (`0xC511A110`) to `node_<id>.sync.jsonl`. Still open: `model.yaml`
   assumes 56 subcarriers but real S3 frames carry 192 (up to 306) and `session_loader`
   truncates; the firmware does not use `tdm_slot`, so nodes are not slot-synchronized;
   per-node CSI rate is 10-20 Hz, not a fixed 20 Hz; default capture port 5566 vs the
   firmware's 5005 (only one process can bind 5005).
7. **`joint_angles` loss weight (`0.01`) and contrastive-pretraining hyperparameters**
   (`noise_std=0.05`, `max_time_shift=4`, `subcarrier_dropout_p=0.1`, `temperature=0.1`
   in `training/contrastive.py`) are reasonable defaults, not tuned against real data.

---

## 10. Quick reference commands

```bash
git clone https://github.com/rjamoriz/BiomechRF-Advanced-DL-Model.git
cd BiomechRF-Advanced-DL-Model
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"   # installs torch/numpy<2.0/pyyaml/pytest + this package

# Smoke test (no hardware, ~seconds)
python scripts/quick_test.py

# Full test suite
pytest -q

# Capture real CSI from 4 nodes (run once hardware is powered/provisioned)
python -m pytorch_advanced_mode.acquisition.udp_capture \
    --session-id 2026-08-05_RUBEN_RUN_10KPH_001 --duration-s 300 \
    --out-dir data/recordings

# Self-supervised pretraining on unlabeled real sessions
biomech-train --stage transfer_pretrain --data-source real \
    --sessions-dir data/recordings/<session_a> data/recordings/<session_b> \
    --epochs 10 --save-checkpoint checkpoints/pretrained_encoder.pt

# Supervised fine-tune from a pretrained checkpoint
biomech-train --stage keypoints --data-source real \
    --sessions-dir data/recordings/<session_c> \
    --load-checkpoint checkpoints/pretrained_encoder.pt \
    --epochs 10 --save-checkpoint checkpoints/stage_keypoints.pt

# Architecture iteration without any hardware
biomech-train --stage cadence --epochs 5
```

`biomech-train` is the `pyproject.toml`-declared console-script entry point for
`pytorch_advanced_mode.training.train:main`; `python -m pytorch_advanced_mode.training.train`
works identically if you prefer not to rely on the installed script being on `PATH`.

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

## 12. P1 paired motion — synthetic research check only (2026-12-17)

`pytorch_advanced_mode.models.paired_motion` is independent of the legacy I/Q model,
its 56-carrier config and its trainer. From this nested root, with the existing project
dependencies (tested with Python 3.11.7, PyTorch 2.0.1 and NumPy 1.26.4):

```bash
PYTHONPATH=src python3 -m pytorch_advanced_mode.models.paired_motion
PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider tests/test_paired_motion.py
```

The dashboard command takes no data and prints one JSON object: `status` (`PASS`),
`parameters` (10612), `architecture`, `outputs` (names only) and `torch_version`.
`synthetic_smoke()` returns the same dictionary. The check exercises finite outputs and
finite, nonzero gradients per parameter tensor on synthetic data. Failure exits nonzero.
No optimizer, checkpoints, recording access, predictions or deployment path. Run
`make test-model` from the enclosing workspace for the full suite.

**Input API.** `load_window(path, window_index=0)` selects `window_starts[window_index]`
through the next 128 samples (8 s). The index is a zero-based window ordinal, not a
sample offset. The derived NPZ holds one continuous series, not copies of overlapping
windows: `amplitude` float32 `[T,4,192]`, `node_mask` bool `[T,4]`, `subcarrier_mask`
bool `[4,192]`, `times_s` float64 `[T]` from zero at 16 Hz, `window_starts` int64 `[W]`.
Columns are receivers 1–4; optional `node_ids` must confirm that order. NumPy decompresses
whole requested members, but the result retains only one window. No files are written.
The loader does not deserialize camera data, labels, target masks or activity.

The result has only the three keyword arguments for
`PairedMotionNet.forward(amplitude, node_mask, subcarrier_mask)`, respectively float32
`[B,128,4,192]`, bool `[B,128,4]` and bool `[B,4,192]` with `B=1` from the loader.
True means usable. Valid amplitudes must be finite and nonnegative; violations are errors.
Inside `forward`, each subcarrier becomes log(1+a) minus its mean over this window's
supported frames (frames inside at least one complete nine-frame span of valid input);
missing, null and unsupported samples are 0. This removes any static per-receiver,
per-carrier gain on 1+a, such as the room and link profile that dominated session 50
(per-carrier time means 14–18 against temporal SD 1.6–6.5). It uses only the window
itself, so no statistic crosses windows, sessions or splits, and it adds no parameters.
The result feeds the shared 1×1 carrier projection. Two unpadded five-tap temporal
convolutions contribute only where all nine input frames are valid. Per-receiver time
means are scaled by learned receiver-specific feature gates and averaged over receivers
with support. No usable span in any batch member raises `ValueError` rather than returning
a bias-only result. This structural check does **not** establish recording eligibility.

**Output API.** One untrained scalar per window (`[B]` per dictionary key):

| Key | Intended meaning, not a validated estimate |
|---|---|
| `runner_logit` | Runner vs empty belt, positive toward runner; not a probability |
| `step_hz` | Nonnegative step frequency, steps/s |
| `vertical_excursion` | Nonnegative median stride range of vertical mid-hip position; use one target scale per experiment (leg lengths or calibrated metres), never pool the two |
| `trunk_deg` | Median stride-mean trunk lean from the belt normal, degrees, positive forward |

Uncertainty and accuracy are unknown. No real training or inference. Any future work
needs §17 and Stage 1 gates, independent reference checks, explicit per-target validity
and matched negatives (not zero-valued movement targets). Split by session/day before
windowing to keep overlapping samples out of held-out data.

**Network inspector trace (2026-12-18).** `pytorch_advanced_mode.models.paired_motion_trace`
is the agent's check since agent 0.4.0. It runs `synthetic_smoke()`, then one traced
forward/backward pass of the same seed-17 weights on two generated windows: (A) four
receivers with a 1 s gap (frames 40–55) on receiver 2, (B) receiver 1 offline. Both use
the 26 null subcarriers of the 192-carrier frame format; masked samples are NaN. The
input is a 2.9 Hz generated modulation, not a recording. The CLI prints the smoke summary
plus `trace`. The default `paired_motion` CLI output is unchanged.

```bash
PYTHONPATH=src python3 -m pytorch_advanced_mode.models.paired_motion_trace
```

Five checks raise `RuntimeError` if any fails: finite outputs; every parameter tensor has
a finite, nonzero gradient; zero gradient on the zero-filled input inside the gap (with a
nonzero gradient on valid frames); scenario B has a zero gradient on receiver 1 and its
outputs are unchanged when that receiver's data is replaced; the recomputed gated mean
equals the input of the linear heads. Gradients are taken on the zero-filled tensor that
the convolutions see, so the gap checks exercise span masking, not `masked_fill`. A test
forces leaky spans and expects these checks to fail.

Maps are base64 uint8 (0–254 data, 255 excluded). Per receiver: input amplitude and
|∂L/∂x| (√ scale) as 48 groups of 4 subcarriers × 128 frames; stem, conv2 and conv3 as
24 channels × 128/124/120 positions. Excluded positions are those whose 1/5/9-frame
window contains a missing frame. These maps carry per-row ranges (`row_min`, `row_max`)
plus the layer range (`min`, `max`), so a viewer can show timing or magnitude. Also
included: pooled `[4,24]`, gates `[4,24]`, fused `[1,24]`, per-receiver share, layer
shapes and parameter counts (sum 10,612), gradient norms per tensor, and stem 1×1 weights
`[24,192]`. About 270 kB. The images show computation and mask isolation for random
weights. They are not learned features, accuracy or athlete information.

**Training scaffold (2026-12-18).** `pytorch_advanced_mode.training.paired_motion_train`
is a guarded leave-one-day-out trainer for P1 archives (`paired_motion.npz`). It shares
nothing with the legacy `training/train.py`. No real training has been run. From the
workspace root:

```bash
make train-check                                   # readiness of every P1 archive; exit 2 = not ready
make train-dry-run                                 # the same code on generated archives
make train-paired SESSIONS="<id> <id> ..." OUT=<new.pt>   # refused (exit 2) unless ready
```

The dashboard (agent 0.5.0) runs the same check with `--json` from Sessions → PyTorch
research → Check training readiness (`review.train_readiness`, exit codes 0 and 2 both
accepted). It is read-only. There is no training button.

- **Reader.** It validates the CSI arrays as `load_window` does, plus the label contract:
  - `derived`, `method_version` 1.0, target names and units, dtypes and shapes;
  - finite labels, `step_hz` > 0 and `vertical_excursion` ≥ 0;
  - `vertical_excursion` and `trunk_deg` labels only with a `step_hz` label;
  - every labelled window passes `local_ok`;
  - `runner_target` lies within `runner_mask`;
  - negatives appear only in `empty_belt` archives, and those carry no movement labels;
  - amplitude is nonnegative.

  Labels come only through the harness's gated masks. Camera arrays are never read. A
  session's day is the local date of `origin_s`. Its athlete is read from the sibling
  `session_metadata.yaml`. A directory without an archive is reported, not skipped.
- **Readiness.** All of these must hold:
  - at least 3 days, each with ≥ 4 non-overlapping labelled movement windows and ≥ 4
    non-overlapping empty-belt windows (8 s each);
  - labelled sessions from one athlete (a missing id counts as another athlete);
  - no missing or invalid archive;
  - unique session ids.
- **Split.** One eligible day is held out at a time. Sessions and their same-day controls
  stay together. Training uses all overlapping windows of the training days. Evaluation
  uses only non-overlapping held-out windows. Label scales, means and the cadence fit come
  from the training fold only.
- **Loss and fit.**
  - Loss: BCE on `runner_logit` where `runner_mask`; Huber (δ = 1) on value/scale per
    target where `target_mask`; the mean over the heads present.
  - Scale = max(training SD, floor). The floors are 0.125 Hz (the P1 7.5 steps/min
    tolerance), 0.01 LL and 1°; the last two are provisional.
  - Head biases start at the training means.
  - AdamW: lr 1e-3, weight decay 1e-2, 20 epochs, batch 16, seed 0.
- **Report.** For each held-out day:
  - MAE and bias in label units, beside a personal-mean baseline;
  - for `vertical_excursion` and `trunk_deg`, a cadence-oracle baseline: a linear fit on
    the camera `step_hz` label, which is stricter than any RF cadence;
  - runner balanced accuracy, against chance 0.5.

  The summary counts the folds that beat each baseline. With 3–5 days no pooled
  confidence interval is claimed.
- **Checkpoint.**
  - The final fit uses all eligible days.
  - `torch.save` writes `{format: biomechrf.paired_motion.checkpoint/1, state_dict, meta}`.
    It writes atomically, never overwrites, and refuses paths inside a recording folder.
  - `load_checkpoint` uses `weights_only=True` and `strict=True`.
  - `meta` is plain JSON:
    - sessions with archive SHA-256, days and athlete;
    - label statistics and the CV summary;
    - hyperparameters and torch/numpy versions;
    - SHA-256 of `paired_motion.py` and the trainer;
    - `validation_status` "Not validated…".
- **Synthetic dry run.** Three generated days, each with two runs and one empty belt
  (40 s each), about 70 s on this Mac. The signal–label relation is invented, so this
  tests plumbing, not learnability.
- **Current state.** Session 50 is NOT READY: 1 day, 0 labelled and 0 empty-belt windows.
- **Tests.** `tests/test_paired_motion_train.py`: invariance to a static gain, reader
  rejections, readiness refusal, held-out-day isolation, loss reduction, and an exact
  checkpoint round trip.
