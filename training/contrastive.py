"""Self-supervised transfer pretraining for the shared CSI encoder/backbone.

This is the "transfer of knowledge from data capture to training" mechanism: you almost
always have far more *unlabeled* real CSI (just walk/run in front of the 4 nodes) than
*labeled* CSI (paired with synced camera/mocap keypoints, or with confirmed injury
outcomes). Pretraining the shared encoder with a temporal contrastive objective on the
cheap unlabeled data, then fine-tuning the (much smaller) supervised heads on top, is the
standard way to transfer that unlabeled signal into the supervised tasks -- conceptually
the same idea as SPECIFICATIONS.md §16.1's "Model A" CSI embedding encoder, but specific
to this project's 4-node encoder + cross-node attention + temporal backbone, so the
pretrained weights land in the exact modules `BiomechRfNet`'s heads sit on top of.

Method: NT-Xent / SimCLR-style loss (Chen et al., 2020) between two augmented views of
the same window, contrasted against all other windows in the batch.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def augment_csi_batch(
    batch: dict[str, torch.Tensor],
    noise_std: float = 0.05,
    max_time_shift: int = 4,
    subcarrier_dropout_p: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Produce one augmented view of a CSI batch for contrastive pretraining.

    Augmentations (chosen to be "the same movement, different nuisance conditions" --
    not augmentations that would change gait/pose semantics):
      - additive Gaussian noise on I/Q (simulates receiver noise variation);
      - small circular time shift (a few samples -- simulates phase-of-gait-cycle jitter,
        not big enough to plausibly change activity/cadence);
      - random subcarrier dropout (simulates the exact "missing subcarrier" condition
        §18 masks already model, so the encoder learns to be robust to it).

    Returns a new batch dict; the input batch is left untouched.
    """
    raw_iq = batch["raw_iq"]
    subcarrier_mask = batch["subcarrier_mask"]

    noisy_iq = raw_iq + torch.randn_like(raw_iq) * noise_std

    shift = int(torch.randint(-max_time_shift, max_time_shift + 1, (1,)).item())
    if shift != 0:
        noisy_iq = torch.roll(noisy_iq, shifts=shift, dims=1)
        node_mask = torch.roll(batch["node_mask"], shifts=shift, dims=1)
        subcarrier_mask = torch.roll(subcarrier_mask, shifts=shift, dims=1)
        treadmill = torch.roll(batch["treadmill"], shifts=shift, dims=1)
    else:
        node_mask = batch["node_mask"]
        treadmill = batch["treadmill"]

    dropout_keep = torch.rand_like(subcarrier_mask, dtype=torch.float32) >= subcarrier_dropout_p
    augmented_subcarrier_mask = subcarrier_mask & dropout_keep

    return {
        "raw_iq": noisy_iq,
        "node_mask": node_mask,
        "subcarrier_mask": augmented_subcarrier_mask,
        "node_geometry": batch["node_geometry"],
        "treadmill": treadmill,
    }


def masked_mean_pool(context: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
    """Pool a [B, T, D] sequence to [B, D], ignoring padded/all-nodes-absent timesteps.

    Args:
        context: [B, T, D]
        key_padding_mask: [B, T] bool, True where the timestep should be EXCLUDED.
    """
    valid = (~key_padding_mask).float().unsqueeze(-1)  # [B, T, 1]
    summed = (context * valid).sum(dim=1)
    count = valid.sum(dim=1).clamp_min(1.0)
    return summed / count


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Normalized temperature-scaled cross-entropy loss (SimCLR), for two batches of
    embeddings `z1[i]` / `z2[i]` that are positive pairs (same window, two augmented
    views); every other combination in the batch is treated as a negative pair.

    Args:
        z1, z2: [B, D]
    Returns:
        scalar loss
    """
    batch_size = z1.shape[0]
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    representations = torch.cat([z1, z2], dim=0)  # [2B, D]
    similarity = representations @ representations.T / temperature  # [2B, 2B]

    # Mask out self-similarity on the diagonal.
    self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z1.device)
    similarity.masked_fill_(self_mask, float("-inf"))

    # Positive pair for row i (0 <= i < B) is at column i+B, and vice versa.
    positive_idx = torch.arange(2 * batch_size, device=z1.device)
    positive_idx = (positive_idx + batch_size) % (2 * batch_size)

    return F.cross_entropy(similarity, positive_idx)
