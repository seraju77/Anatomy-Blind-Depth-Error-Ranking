"""Error-ranking heads (Section 3.3 of the paper).

* ``LocalHead``  - local-cue head, 5x5 receptive field (``arch="rf5"``), selected in development.
* ``ContextHead`` - context-cue head, 17x17 field plus an image-wide feature mean, comparator.

Both heads standardise their input with the training-set channel statistics ``mu``/``sd``.
``switch_off_constant_inputs`` applies the correction used in the final evaluation: any
channel whose training SD was below 0.01 (only the dark cue) is switched off.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LocalHead(nn.Module):
    def __init__(self, cin: int = 12, arch: str = "rf5", width: int = 48):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, cin, 1, 1))
        self.register_buffer("sd", torch.ones(1, cin, 1, 1))
        dil = {"rf1": [0, 0, 0], "rf5": [1, 1, 0], "rf13": [1, 2, 3]}[arch]
        layers, c = [], cin
        for d in dil:
            conv = nn.Conv2d(c, width, 1) if d == 0 else nn.Conv2d(c, width, 3, padding=d, dilation=d, padding_mode="replicate")
            layers += [conv, nn.GELU()]
            c = width
        self.net = nn.Sequential(*layers, nn.Conv2d(width, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mu) / self.sd)[:, 0]


def _block(i: int, o: int, d: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, padding_mode="replicate"), nn.GroupNorm(8, o), nn.GELU())


class ContextHead(nn.Module):
    """Three dilated 3x3 blocks (1, 2, 4), concatenation with the image mean, fusion, output (Eq. 13)."""

    def __init__(self, cin: int = 12, width: int = 32):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, cin, 1, 1))
        self.register_buffer("sd", torch.ones(1, cin, 1, 1))
        self.a, self.b, self.c = _block(cin, width), _block(width, width, 2), _block(width, width, 4)
        self.d = _block(2 * width, width)   # fusion block phi (name kept for checkpoint compatibility)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c(self.b(self.a((x - self.mu) / self.sd)))
        g = h.mean((2, 3), keepdim=True).expand_as(h)
        return self.out(self.d(torch.cat([h, g], 1)))[:, 0]


@torch.no_grad()
def set_input_statistics(head: nn.Module, x: torch.Tensor) -> None:
    """Channel mean and SD of up to 256 training frames (B x C x H x W), SD + 1e-4 as in training."""
    head.mu.copy_(x.mean((0, 2, 3), keepdim=True))
    head.sd.copy_(x.std((0, 2, 3), keepdim=True) + 1e-4)


@torch.no_grad()
def switch_off_constant_inputs(head: nn.Module, threshold: float = 0.01) -> list[int]:
    """Corrected inference: divide channels with training SD < threshold by 1e9 (returns their indices)."""
    bad = head.sd.flatten() < threshold
    head.sd[0, bad] = 1e9
    return torch.nonzero(bad).flatten().tolist()


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
