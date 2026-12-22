"""Anatomy-blind cues computed from one pass of a frozen monocular depth model.

All twelve cues are computed from the predicted inverse depth ``d`` and the frame
luminance ``L``; reference depth is never used. The implementation follows the
notebooks in ``notebooks/`` (cells ``geometry``, ``shading`` and ``local_cues``).

Cue order (channel index):
    0 depth gradient     1 local relief       2 incidence cosine   3 normal variation
    4 stimulus x         5 stimulus y         6 stimulus z
    7 shading residual   8 residual detail    9 local contrast    10 saturated   11 dark
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CUE_NAMES = [
    "depth gradient", "local relief", "incidence cosine", "normal variation",
    "stimulus x", "stimulus y", "stimulus z",
    "shading residual", "residual detail", "local contrast", "saturated", "dark",
]
GEOMETRIC, STIMULUS, PHOTOMETRIC = [0, 1, 2, 3], [4, 5, 6], [7, 8, 9, 10, 11]

# values used in the paper
SIGMA = 0.263   # far-to-near shift, fitted on 100 training (T1) frames
FOCAL = 0.5     # nominal focal length as a fraction of image width, f0 = 0.5 W
ALPHA = 0.10    # lamp displacement as a fraction of the median depth


def med(x: torch.Tensor) -> torch.Tensor:
    """Per-image median of a B x H x W map, broadcastable to B x H x W."""
    return x.flatten(1).median(1).values.view(-1, 1, 1)


def box(t: torch.Tensor, k: int) -> torch.Tensor:
    """k x k box mean B_k[.] of a B x H x W map (replicate padding)."""
    return F.avg_pool2d(F.pad(t[:, None], (k // 2,) * 4, mode="replicate"), k, 1)[:, 0]


def normalise_depth(d: torch.Tensor) -> torch.Tensor:
    """d_tilde = (d - med d) / mean|d - med d|, removes scale and shift."""
    m = med(d)
    return (d - m) / ((d - m).abs().flatten(1).mean(1).view(-1, 1, 1) + 1e-6)


def surface(d: torch.Tensor, sigma: float = SIGMA, focal: float = FOCAL):
    """Scale-free surface from inverse depth (Eqs. 3-4).

    Returns points X (B x 3 x H x W), unit normals n facing the camera and the
    median depth m_z (B x 1 x 1).
    """
    B, H, W = d.shape
    lo = torch.quantile(d.flatten(1), 0.02, dim=1).view(B, 1, 1)
    hi = torch.quantile(d.flatten(1), 0.98, dim=1).view(B, 1, 1)
    z = 1.0 / (((d - lo) / (hi - lo + 1e-6)).clamp(0, 1) + sigma)
    z = F.avg_pool2d(F.pad(z[:, None], (4, 4, 4, 4), mode="replicate"), 9, 1)[:, 0]
    v, u = torch.meshgrid(torch.arange(H, device=d.device), torch.arange(W, device=d.device), indexing="ij")
    f = focal * W
    X = torch.stack([(u - (W - 1) / 2) / f * z, (v - (H - 1) / 2) / f * z, z], 1)
    Xp = F.pad(X, (2, 2, 2, 2), mode="replicate")
    dx = Xp[:, :, 2:-2, 4:] - Xp[:, :, 2:-2, :-4]
    dy = Xp[:, :, 4:, 2:-2] - Xp[:, :, :-4, 2:-2]
    n = F.normalize(torch.cross(dx, dy, dim=1), dim=1)
    n = n * torch.sign((n * -X).sum(1, keepdim=True) + 1e-9)
    return X, n, med(z)


def shading(X: torch.Tensor, n: torch.Tensor, light: torch.Tensor) -> torch.Tensor:
    """Lambertian point-light shading with inverse-square falloff (Eq. 7)."""
    L = light - X
    r2 = (L * L).sum(1).clamp_min(1e-6)
    cos = ((n * L).sum(1) / r2.sqrt()).clamp_min(0.05)
    return cos / r2


def stimulus(X: torch.Tensor, n: torch.Tensor, mz: torch.Tensor, alpha: float = ALPHA):
    """Virtual-light stimulus cues s_x, s_y, s_z (Eqs. 8 and 10) and the reference shading S0.

    For each axis k the lamp is moved by +/- eps e_k, eps = alpha * med z. The response
    r = log clip(R / med R, 1/3, 3) with R = S(+/- eps e_k) / S0 is computed analytically
    on the predicted surface; no image is rendered and the depth model is not run again.
    """
    B = X.shape[0]
    zero = torch.zeros(B, 3, 1, 1, device=X.device)
    S0 = shading(X, n, zero).clamp_min(1e-9)
    out = []
    for k in range(3):
        r = []
        for sign in (1.0, -1.0):
            light = torch.zeros(B, 3, 1, 1, device=X.device)
            light[:, k] = sign * alpha * mz.view(-1, 1, 1)
            ratio = shading(X, n, light) / S0
            r.append((ratio / med(ratio)).clamp(1 / 3, 3).log())
        s = (r[0] - r[1]) / 2
        out.append(s.abs() if k < 2 else s)   # |s_x|, |s_y| are mirror-invariant; the sign of s_z is kept
    return out, S0


def local_cues(img: torch.Tensor, d: torch.Tensor, sigma: float = SIGMA, alpha: float = ALPHA,
               focal: float = FOCAL) -> torch.Tensor:
    """All twelve cues.

    Args:
        img: B x 3 x H x W RGB frame in [0, 1] (same size as ``d``).
        d:   B x H x W inverse depth of the frozen model (affine-invariant).
    Returns:
        B x 12 x H x W cue tensor, in the order of ``CUE_NAMES``.
    """
    X, n, mz = surface(d, sigma, focal)
    nd = normalise_depth(d)
    grad = lambda t: torch.stack(torch.gradient(t, dim=(1, 2)), 0).pow(2).sum(0).sqrt()
    # geometric
    g1 = (box(grad(nd), 5) * 20).clamp(0, 5)
    g2 = ((nd - box(nd, 31)) * 3).clamp(-5, 5)
    g3 = (n * -F.normalize(X, dim=1)).sum(1).clamp(-1, 1)
    g4 = (box((grad(n[:, 0]) + grad(n[:, 1]) + grad(n[:, 2])) / 3, 5) * 10).clamp(0, 5)
    # virtual-light stimulus
    stim, S0 = stimulus(X, n, mz, alpha)
    # photometric
    lum = (img * torch.tensor([0.299, 0.587, 0.114], device=img.device).view(1, 3, 1, 1)).sum(1)
    a = (lum ** 2.2).clamp_min(1e-4)
    rho = ((a / med(a)).log() - (S0 / med(S0)).log()).clamp(-5, 5)
    mu = box(lum, 9)
    std = (box(lum * lum, 9) - mu * mu).clamp_min(0).sqrt()
    photo = [rho, (rho - box(rho, 31)).clamp(-5, 5), (std / (mu + 0.05)).clamp(0, 3),
             (lum > 0.95).float(), (lum < 0.08).float()]
    return torch.stack([g1, g2, g3, g4] + stim + photo, 1)
