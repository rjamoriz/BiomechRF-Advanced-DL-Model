"""Training entrypoint implementing the §17.2 staged progression, now with:

  1. real-data support (`--data-source real`), reading sessions captured by
     `acquisition/udp_capture.py` through the tested `RealCsiSessionDataset`;
  2. checkpoint save/load, so weights actually persist between runs;
  3. a `transfer_pretrain` stage: self-supervised contrastive pretraining of the shared
     encoder/backbone on unlabeled real CSI (see `training/contrastive.py`) -- the
     "transfer of knowledge from data capture to training" step. Pretrain once on lots of
     cheap unlabeled walking/running sessions, save a checkpoint, then `--load-checkpoint`
     it as the starting point for the supervised stages (cadence -> ... -> injury_risk),
     which typically have far less labeled data (paired keypoints, confirmed injuries).

Examples (after `pip install -e .` from the repo root):
    # 1) Self-supervised pretrain on unlabeled real CSI (no keypoints/labels needed)
    python -m pytorch_advanced_mode.training.train --stage transfer_pretrain --data-source real \\
        --sessions-dir data/recordings/2026-08-01_RUN_001 data/recordings/2026-08-02_RUN_002 \\
        --epochs 10 --save-checkpoint checkpoints/pretrained_encoder.pt

    # 2) Fine-tune supervised stages on top of the pretrained encoder
    python -m pytorch_advanced_mode.training.train --stage cadence --data-source real \\
        --sessions-dir data/recordings/2026-08-03_RUN_003 \\
        --load-checkpoint checkpoints/pretrained_encoder.pt \\
        --epochs 5 --save-checkpoint checkpoints/stage_cadence.pt

    # 3) Still works with zero hardware, for architecture iteration:
    python -m pytorch_advanced_mode.training.train --stage cadence --epochs 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from pytorch_advanced_mode.models.biomech_rf_net import BiomechRfNet
from pytorch_advanced_mode.training.contrastive import augment_csi_batch, masked_mean_pool, nt_xent_loss
from pytorch_advanced_mode.training.dataset import build_dataset
from pytorch_advanced_mode.training.losses import STAGE_LOSS_KEYS, compute_losses, total_loss

# Keys the model never expects as an input -- everything else in a batch dict is passed
# straight to the model, so any supervised label just needs to be added to the dataset
# and popped into `targets` here without touching the model or the DataLoader.
_TARGET_KEYS = (
    "cadence_spm_target",
    "gait_phase_target",
    "activity_target",
    "lr_phase_target",
    "stance_flight_target",
    "keypoints_target",
    "keypoints_valid",
    "asymmetry_target",
    "fatigue_target",
)


def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    # Use the intersection of keys across the batch, not just batch[0]'s keys: a
    # RealCsiSessionDataset built from multiple sessions may mix windows that do and
    # don't have paired keypoints.jsonl labels, so per-item key sets can differ.
    common_keys = set(batch[0].keys())
    for item in batch[1:]:
        common_keys &= set(item.keys())

    out: dict[str, torch.Tensor] = {}
    for key in common_keys:
        out[key] = torch.stack([item[key] for item in batch], dim=0)
    # node_geometry is shared across the whole dataset; collapse the batch dim back down.
    if "node_geometry" in out:
        out["node_geometry"] = out["node_geometry"][0]
    return out


def _split_targets(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pops every known label key out of `batch` (in place) and returns them separately,
    so `model(batch)` only ever sees actual model inputs."""
    return {key: batch.pop(key) for key in _TARGET_KEYS if key in batch}


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_model(config: dict) -> BiomechRfNet:
    data_cfg = config["data"]
    model_cfg = config["model"]
    return BiomechRfNet(
        num_subcarriers=data_cfg["num_subcarriers"],
        embedding_dim=model_cfg["embedding_dim"],
        num_keypoints=data_cfg["num_keypoints"],
        asymmetry_feature_dim=data_cfg["asymmetry_feature_dim"],
        encoder_conv_channels=tuple(model_cfg["encoder"]["conv_channels"]),
        cross_attn_heads=model_cfg["cross_node_attention"]["num_heads"],
        temporal_layers=model_cfg["temporal_backbone"]["num_layers"],
        temporal_heads=model_cfg["temporal_backbone"]["num_heads"],
        temporal_ff_dim=model_cfg["temporal_backbone"]["ff_dim"],
        dropout=model_cfg["temporal_backbone"]["dropout"],
    )


def save_checkpoint(model: BiomechRfNet, path: Path, stage: str, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "stage": stage, "config": config}, path)
    print(f"[checkpoint] saved -> {path}")


def load_checkpoint(model: BiomechRfNet, path: Path, device: str = "cpu") -> None:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    print(f"[checkpoint] loaded <- {path} (from stage='{checkpoint.get('stage', '?')}'); "
          f"{len(missing)} missing keys, {len(unexpected)} unexpected keys")
    if missing:
        print(f"[checkpoint]   missing (freshly-initialized): {missing}")


def build_dataloader(
    data_source: str,
    config: dict,
    sessions_dir: list[Path] | None,
    batch_size: int,
) -> DataLoader:
    dataset = build_dataset(data_source=data_source, config=config, session_dirs=sessions_dir)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate, drop_last=True)


def train_transfer_pretrain(
    model: BiomechRfNet,
    loader: DataLoader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
    temperature: float = 0.1,
) -> None:
    """Self-supervised contrastive pretraining of encoder + cross-node-attention +
    backbone (no task heads touched -- see `BiomechRfNet.encode_context`).

    Needs no labels at all, so this is the stage to point at the largest pile of raw
    captured sessions you have, even if most of them have no synced keypoints/injury
    labels.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            _split_targets(batch)  # discard any labels if present -- unused in this stage

            view1 = augment_csi_batch(batch)
            view2 = augment_csi_batch(batch)

            optimizer.zero_grad()
            context1, mask1 = model.encode_context(view1)
            context2, mask2 = model.encode_context(view2)
            z1 = masked_mean_pool(context1, mask1)
            z2 = masked_mean_pool(context2, mask2)

            loss = nt_xent_loss(z1, z2, temperature=temperature)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        print(f"[stage=transfer_pretrain] epoch {epoch + 1}/{epochs}  "
              f"nt_xent_loss={epoch_loss / max(num_batches, 1):.4f}")


def train_supervised_stage(
    model: BiomechRfNet,
    loader: DataLoader,
    stage: str,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    active_terms = STAGE_LOSS_KEYS[stage]

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            targets = _split_targets(batch)

            optimizer.zero_grad()
            outputs = model(batch)
            losses = compute_losses(outputs, targets, active_terms)
            if not losses:
                raise RuntimeError(
                    f"Stage '{stage}' has no matching targets in this dataset. "
                    f"Expected one of {active_terms} -- for real data, check that "
                    f"keypoints.jsonl / labels were provided alongside the session."
                )
            loss = total_loss(losses)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        print(f"[stage={stage}] epoch {epoch + 1}/{epochs}  loss={epoch_loss / max(num_batches, 1):.4f}")


def train(
    stage: str,
    epochs: int,
    config_path: Path,
    device: str = "cpu",
    data_source: str = "synthetic",
    sessions_dir: list[Path] | None = None,
    load_checkpoint_path: Path | None = None,
    save_checkpoint_path: Path | None = None,
) -> BiomechRfNet:
    config = load_config(config_path)
    if stage not in STAGE_LOSS_KEYS:
        raise ValueError(f"Unknown stage '{stage}'. Valid stages: {sorted(STAGE_LOSS_KEYS)}")

    loader = build_dataloader(
        data_source=data_source,
        config=config,
        sessions_dir=sessions_dir,
        batch_size=config["training"]["batch_size"],
    )

    model = build_model(config).to(device)
    if load_checkpoint_path is not None:
        load_checkpoint(model, load_checkpoint_path, device=device)

    training_cfg = config["training"]
    if stage == "transfer_pretrain":
        train_transfer_pretrain(
            model, loader, epochs, training_cfg["learning_rate"], training_cfg["weight_decay"], device
        )
    else:
        train_supervised_stage(
            model, loader, stage, epochs, training_cfg["learning_rate"], training_cfg["weight_decay"], device
        )

    if save_checkpoint_path is not None:
        save_checkpoint(model, save_checkpoint_path, stage, config)

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Biomechanic RF PyTorch model.")
    parser.add_argument("--stage", default="cadence", choices=sorted(STAGE_LOSS_KEYS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "model.yaml"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-source", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument(
        "--sessions-dir", type=Path, nargs="+", default=None,
        help="One or more session directories (each containing node_*.csi.jsonl) for --data-source real.",
    )
    parser.add_argument("--load-checkpoint", type=Path, default=None)
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    train(
        stage=args.stage,
        epochs=args.epochs,
        config_path=args.config,
        device=args.device,
        data_source=args.data_source,
        sessions_dir=args.sessions_dir,
        load_checkpoint_path=args.load_checkpoint,
        save_checkpoint_path=args.save_checkpoint,
    )


if __name__ == "__main__":
    main()
