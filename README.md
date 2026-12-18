# pytorch_advanced_mode — Biomechanic RF Advanced PyTorch DL Model

Advanced PyTorch modeling workspace for the **Biomechanic RF** product concept: four
ESP32-S3 WiFi CSI nodes around a runner, turned into RF-estimated biomechanics and
injury-risk trends. Originally developed inside the
[`ruvnet/RuView`](https://github.com/ruvnet/RuView) monorepo (see its
`SPECIFICATIONS.md`, §17–§22, "Biomechanic RF" product spec) and extracted here as a
standalone, focused repo. This is a real, runnable, multi-task PyTorch model that:

1. ingests raw CSI (I/Q) from **four ESP32-S3 nodes**;
2. estimates gait phase, cadence, stance/flight probability, and a probabilistic
   3D RF-estimated skeleton;
3. derives biomechanical proxies (joint-angle curves, asymmetry, loading proxies);
4. tracks an athlete's longitudinal baseline and seasonal deviation;
5. predicts joint/tissue-specific **injury-risk trends** over 7/14/28-day horizons
   using a discrete-time hazard model — not a single undefined "injury probability".

> **Naming note**: the package is `pytorch_advanced_mode` (underscored) so it stays
> importable as a Python package; see "Why a `src/` layout?" below for why the exact
> directory name no longer matters at all now (a real bug we hit and fixed).

Per SPECIFICATIONS.md §2.1, this code and its docstrings use **required terminology**
(`RF-estimated skeleton`, `biomechanical proxy`, `joint-motion estimate`,
`loading proxy`, `injury-risk trend`, `deviation from personal baseline`,
`model confidence`, `signal confidence`) and avoids prohibited claims
(no "diagnosis", no "guaranteed prevention", no "exact injury prediction"). This is
**not a medical device**.

See [`CONTEXT.md`](CONTEXT.md) for full engineering context: architecture rationale,
verified wire formats, bug history, decisions log, and prioritized open items.

## Layout

```text
pytorch_advanced_mode/            # repo root
├── pyproject.toml                # package metadata; `pip install -e .` makes the
│                                 # `pytorch_advanced_mode` package importable from
│                                 # anywhere, regardless of what this repo/clone folder
│                                 # is named (see "Setup" below for why this matters)
├── requirements.txt              # pinned deps, for non-editable / CI installs
│                                 # (pytest config lives in pyproject.toml's
│                                 #  [tool.pytest.ini_options] -- no separate pytest.ini)
├── checkpoints/                  # saved model weights land here (git-ignored payloads)
├── scripts/
│   └── quick_test.py             # end-to-end smoke test: synthetic data -> model -> outputs
├── tests/                        # 34 tests, see "Quick start" below
└── src/
    └── pytorch_advanced_mode/    # the actual installable package
        ├── config/
        │   └── model.yaml            # architecture + training hyperparameters
        ├── acquisition/
        │   ├── udp_capture.py          # REAL capture: raw ADR-018 UDP -> per-node .csi.jsonl
        │   └── session_loader.py       # loads a captured session dir into aligned dense arrays
        ├── data/
        │   ├── schema.py              # dataclasses: CsiFrame, NodeGeometry, SessionMetadata
        │   └── synthetic.py           # synthetic 4-node CSI generator (no hardware needed)
        ├── preprocessing/
        │   └── csi_preprocessing.py   # §18: amplitude/phase, unwrap, Hampel filter, windows
        ├── models/
        │   ├── csi_encoder.py          # per-node shared CSI encoder
        │   ├── cross_node_attention.py # cross-node attention with node geometry bias
        │   ├── temporal_backbone.py    # temporal gait Transformer
        │   ├── heads.py                # activity/cadence/gait-phase/pose/asymmetry/... heads
        │   ├── biomech_rf_net.py       # full model per §17.1 tensor contract
        │   ├── kinematics.py            # 3D body (pelvis) coordinate frame + joint angles/velocity
        │   ├── baseline.py             # §20: Welford-based athlete digital baseline tracker
        │   └── injury_risk.py          # §21: discrete-time hazard model for injury-risk trends
        ├── training/
        │   ├── dataset.py              # SyntheticCsiWindowDataset + RealCsiSessionDataset
        │   ├── contrastive.py           # self-supervised pretraining (augmentations + NT-Xent)
        │   ├── losses.py                # multi-task loss (per §17.2 progression)
        │   └── train.py                 # training loop: synthetic/real data, checkpoints, stages
        └── evaluation/
            └── metrics.py               # signal/gait/pose/risk metrics
```

### Why a `src/` layout?

This started as a subdirectory of a much larger repo (`ruvnet/RuView`), where a
`sys.path` hack made `import pytorch_advanced_mode` work only because the *enclosing*
folder happened to contain a subfolder literally named `pytorch_advanced_mode`. Once this
became its own standalone repo, that assumption broke: a fresh `git clone` lands in a
folder named after the **repo** (e.g. `BiomechRF-Advanced-DL-Model`), not
`pytorch_advanced_mode`, so the old hack silently failed on a clean clone. The fix is the
standard one: declare the package name explicitly in `pyproject.toml` and install it
(`pip install -e .`) rather than guessing sys.path from directory names. See
`CONTEXT.md` §7 (bug history) for the full story.

## Setup

```bash
git clone https://github.com/rjamoriz/BiomechRF-Advanced-DL-Model.git
cd BiomechRF-Advanced-DL-Model
python -m venv .venv && source .venv/bin/activate
pip install -e .        # installs torch/numpy/pyyaml + makes the package importable
pip install -e ".[dev]" # add pytest, if you don't already have it
```

In VS Code, use **Python: Select Interpreter** to select the environment with
PyTorch installed. If you also work on the BiomechRF capture harness, open
this model folder in a separate window to keep its interpreter independent of
the camera-only `.venv-capture` environment.

> **NumPy version note**: `pyproject.toml` pins `numpy<2.0` deliberately. NumPy 2.x
> changed its C ABI in a way that breaks `torch<2.1` ("Failed to initialize NumPy:
> _ARRAY_API not found"). If you're using a newer torch (>=2.1) in your own environment
> and want NumPy 2.x, that's fine — just be aware this is why the pin exists.

## Real data capture (no hardware simulation)

1. **Capture** raw CSI directly off the wire, decoding the exact ADR-018 binary frame
   format the ESP32-S3 firmware emits (verified byte-for-byte against
   `firmware/esp32-csi-node/main/csi_collector.c` and the Rust reference decoder in
   `v2/crates/wifi-densepose-hardware/src/esp32_parser.rs` in the upstream
   `ruvnet/RuView` repo — see `CONTEXT.md` §4 for the full byte layout copied here):

   ```bash
   python -m pytorch_advanced_mode.acquisition.udp_capture \
       --port 5566 --session-id 2026-08-05_RUBEN_RUN_10KPH_001 \
       --duration-s 300 --out-dir data/recordings
   ```

   This writes one `node_<id>.csi.jsonl` per node under
   `data/recordings/<session-id>/`. It talks directly to the firmware's UDP stream, so it
   works whether or not the RuView sensing-server's `/api/v1/recording/*` endpoints are
   wired up in your build.

2. Add a `node_geometry.yaml` next to the session directories (see
   `tests/test_real_dataset.py` for the exact shape) and, optionally, a
   `session_metadata.yaml` (speed/gradient, §14) inside each session directory.

3. (Optional, for supervised fine-tuning) Add a `keypoints.jsonl` inside the session
   directory with paired 3D labels from a synced reference system (camera/mocap, §2.2),
   one line per reference frame: `{"host_received_ns": ..., "keypoints": [[x,y,z], ...17]}`
   in the COCO-17 order documented in `models/kinematics.py`.

4. Train:

   ```bash
   biomech-train --stage keypoints --data-source real \
       --sessions-dir data/recordings/2026-08-05_RUBEN_RUN_10KPH_001 \
       --epochs 10 --save-checkpoint checkpoints/keypoints_stage.pt
   ```

## 3D body coordinate system (`models/kinematics.py`)

`BiomechRfNet`'s pose head outputs 17 unordered 3D points in whatever coordinate frame
the raw CSI happens to live in ("world" = the fixed 4-node RF geometry frame from §6: X/Y
horizontal room axes, Z vertical). `models/kinematics.py` adds the missing biomechanical
layer on top:

- **COCO-17 keypoint order** (`KEYPOINT_NAMES`/`KEYPOINT_INDEX`) — the convention any
  paired-label `keypoints.jsonl` should follow so supervision is unambiguous.
- **Pelvis-attached body frame** (`build_pelvis_frame`, `world_to_pelvis_frame`): origin =
  hip midpoint, local X = mediolateral (right hip -> left hip), local Y = the runner's
  instantaneous forward heading, local Z = vertical. This removes the runner's absolute
  treadmill position/heading so "vertical oscillation", "lateral sway", etc. are computed
  relative to the athlete, not to which of the 4 fixed nodes they happened to be facing.
- **Joint angles** (`joint_angle_deg`, `knee_flexion_angle_deg`, `hip_flexion_proxy_deg`):
  frame-independent 3-point angles (§19.4's "technical", not "anatomical", angle
  convention — documented in the docstring, including why it's a proxy, not a validated
  clinical measurement).
- **Displacement/velocity** (`finite_difference_derivative`, `vertical_oscillation`,
  `left_right_asymmetry`): the actual "displacement of the articulations" math, verified
  against hand-computable geometric cases in `tests/test_kinematics.py` (e.g. a 90-degree
  bend really does come back as 90.0 +/- numerical epsilon).

`training/losses.py`'s `joint_angles` loss term uses this module directly: when a batch
has `keypoints_target`, predicted vs. true knee/hip angles are compared in *degrees*, in
addition to (not instead of) the raw XYZ `pose` loss.

## Transfer learning: unlabeled capture -> pretraining -> supervised fine-tune

You'll always have far more unlabeled CSI (just walk/run past the 4 nodes) than labeled
CSI (paired keypoints, confirmed injuries). `training/contrastive.py` implements a
SimCLR-style self-supervised objective (`nt_xent_loss`) over two augmented views of the
same window (`augment_csi_batch`: noise + small time-shift + subcarrier dropout),
training only the shared encoder / cross-node-attention / temporal backbone
(`BiomechRfNet.encode_context`) with no labels at all:

```bash
# 1) Pretrain on all your unlabeled captured sessions
biomech-train --stage transfer_pretrain --data-source real \
    --sessions-dir data/recordings/session_a data/recordings/session_b \
    --epochs 10 --save-checkpoint checkpoints/pretrained_encoder.pt

# 2) Fine-tune supervised stages starting from those weights
biomech-train --stage cadence --data-source real \
    --sessions-dir data/recordings/session_c \
    --load-checkpoint checkpoints/pretrained_encoder.pt \
    --epochs 5 --save-checkpoint checkpoints/stage_cadence.pt
```

Every `--save-checkpoint`/`--load-checkpoint` round-trips a full `state_dict` (see
`training/train.py::save_checkpoint`/`load_checkpoint`) — training now actually persists
between runs instead of discarding the model when the process exits.

## Tensor contract (§17.1)

```text
Input:
  raw_iq:          float32 [B, T, 4, S, 2]
  node_mask:       bool    [B, T, 4]
  subcarrier_mask: bool    [B, T, 4, S]
  node_geometry:   float32 [4, 6]
  treadmill:       float32 [B, T, speed_gradient_features]

Outputs:
  cadence_spm:          float32 [B, T]
  gait_phase_sin_cos:   float32 [B, T, 2]
  stance_probability:   float32 [B, T, 2]
  keypoints:            float32 [B, T, J, 3]
  keypoint_confidence:  float32 [B, T, J]
  asymmetry_features:   float32 [B, T, K]
  quality_score:        float32 [B, T]
```

## Quick start

```bash
# See "Setup" above for the full pip install -e . flow; once installed:

# End-to-end smoke test with synthetic 4-node CSI (no hardware required)
python scripts/quick_test.py

# Unit tests (34 tests: tensor-contract shapes, kinematics geometry, UDP decoder
# byte-format round-trips, real-data pipeline, checkpointing, contrastive pretraining)
pytest -q
```

## Training order (§17.2)

Do **not** start with injury prediction. `training/train.py` exposes one stage per task
so the progression required by the spec can be followed, with an added `transfer_pretrain`
stage before everything else (self-supervised, no labels required -- see above):

```text
0. transfer_pretrain (self-supervised, unlabeled real CSI)
1. packet/signal quality        6. left/right phase assignment
2. empty/present/moving         7. stance/flight probability
3. walking/running              8. pelvis & torso trajectory
4. cadence                      9. lower-limb keypoints
5. gait-cycle phase             10. joint-angle curves -> 11. biomech proxies
                                 12. longitudinal baseline deviation
                                 13. injury-risk trends
```

```bash
biomech-train --stage cadence --epochs 5
biomech-train --stage gait_phase --epochs 5
biomech-train --stage full --epochs 20
```

## Performance note

`scripts/quick_test.py` and `tests/` use small model dimensions on purpose and run in
seconds. The full-size config (`config/model.yaml`, 128-dim embeddings, 4 transformer
layers, batch 16) can be noticeably slower on machines where the installed PyTorch build
lacks OpenMP (check with `python -c "import torch; print(torch.__config__.parallel_info())"`
— if it prints `OpenMP not found`, that's why). If `training/train.py` feels slow, either
install a PyPI PyTorch wheel (usually ships with OpenMP) in a dedicated venv, or shrink
`model.embedding_dim` / `model.temporal_backbone.num_layers` / `training.batch_size` in
`config/model.yaml` for fast local iteration.

## Status

This is a **working scaffold with real forward/backward passes**, trained and validated
against synthetic data and on-disk real-format fixtures (34 passing tests) — but **not
yet fit on actual recorded 4-node sessions from your athletes**. No biomechanical or
injury-risk output should be surfaced in a product UI until it goes through the
validation strategy in §23 of `SPECIFICATIONS.md`.

### Known gaps / good next steps

- **No labeling pipeline yet for cadence/gait-phase/activity ground truth on real data.**
  `RealCsiSessionDataset` only produces `keypoints_target` (from an optional
  `keypoints.jsonl`) — cadence/gait-phase/activity/stance-flight labels for real sessions
  still need a source (e.g. a reference foot-pod/IMU, manual annotation, or derived via
  peak-detection on paired keypoints once those exist).
- **Injury-risk training on real data** (`models/injury_risk.py`) needs a real weekly
  feature pipeline bridging `models/baseline.py` deviations + `data/schema.py`'s
  `TrainingExposure`/`InjuryEvent` records into the `[B, weeks, F]` tensor
  `InjuryRiskModel` expects — not yet wired into `training/train.py`.
- **Cross-node time sync** currently relies on host-received wall-clock time
  (`host_received_ns`), matching §13.2's honest `"device_time_ns": null` placeholder;
  revisit if/when the mesh timesync ADRs are validated for this deployment.
