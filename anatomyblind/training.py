"""Target error, training objective and optimisation settings (Eqs. 1, 2 and 14)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def aligned_log_error(pred_inv_depth: np.ndarray, ref_inv_depth: np.ndarray, mask: np.ndarray, border: int = 4):
    """Per-frame least-squares scale and shift in inverse depth, then e = min(|log q - log y|, 2).

    Returns (e, q, valid_mask, ok). ``ok`` is False if fewer than 500 valid pixels remain.
    Reference depth is used here only; the head never receives it.
    """
    m = mask.copy()
    m[:border] = m[-border:] = False
    m[:, :border] = m[:, -border:] = False
    if m.sum() < 500:
        return np.zeros_like(pred_inv_depth), np.zeros_like(pred_inv_depth), m, False
    p, y = pred_inv_depth[m], ref_inv_depth[m]
    s, t = np.linalg.lstsq(np.stack([p, np.ones_like(p)], 1), y, rcond=None)[0]
    q = np.maximum(s * pred_inv_depth + t, 0.5 * np.percentile(y, 1))
    e = np.where(m, np.clip(np.abs(np.log(q) - np.log(np.maximum(ref_inv_depth, 1e-6))), 0, 2), 0)
    return e.astype(np.float32), q.astype(np.float32), m, True


def pairwise_rank_loss(o: torch.Tensor, e: torch.Tensor, m: torch.Tensor, k: int = 4096) -> torch.Tensor:
    """Pairwise logistic order term on k pixel pairs drawn uniformly from all valid pixels of the batch."""
    o, e = o[m], e[m]
    i = torch.randint(len(o), (k,), device=o.device)
    j = torch.randint(len(o), (k,), device=o.device)
    return F.softplus(-(o[i] - o[j]) * torch.sign(e[i] - e[j])).mean()


def error_ranking_loss(o: torch.Tensor, e: torch.Tensor, m: torch.Tensor, lam: float = 0.5) -> torch.Tensor:
    """Value term SmoothL1(o, log(e + 0.01)) plus lambda times the order term (Eq. 14)."""
    return F.smooth_l1_loss(o[m], torch.log(e + 0.01)[m]) + lam * pairwise_rank_loss(o, e, m)


TRAINING = dict(
    optimiser="AdamW", lr=2e-3, weight_decay=1e-2, schedule="cosine", epochs=20,
    batch_frames=16, grad_clip=5.0, pairs=4096, lam=0.5, seeds=(0, 1, 2),
    augmentation="horizontal mirror p=0.5 (image heads also: gamma exp(+-0.35), channel gain 0.8-1.2)",
    checkpoint="lowest AUSE on every third T2 frame",
)
