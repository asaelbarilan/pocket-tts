"""The student: a small bidirectional character encoder that stands in for RenikudPlus.

It emits the same thing the conditioner consumes -- 13 tapped layer states, 1024 wide, one
per character -- so it is a drop-in for the tower, not for the conditioner. The fusion's
per-layer LayerNorms, learned softmax mix, voting and gate stay exactly as trained.

A 4-layer student has no 13 layers to tap, so it emits 13 vectors from its top layer through
13 linear heads. Those heads dominate the parameter count (13 x d x 1024), which is why `taps`
can be low-rank: a shared d->rank projection then 13 rank->1024 heads.

Sizes at d=320, 6 layers: 11.7M full-rank taps, 5.3M at rank 128. The field's working range
is 4-15M (Turc 2019 ~4M floor, TinyBERT-4 at 14.5M), and Nakdimon does Hebrew diacritics at a
few million, so this is the right neighbourhood rather than a guess.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class CharStudent(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_taps: int = 13,
        teacher_hidden: int = 1024,
        d_model: int = 320,
        n_layers: int = 6,
        n_heads: int = 8,
        ff_mult: int = 4,
        max_len: int = 2048,
        tap_rank: int | None = None,
        tap_depth: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_taps = n_taps
        self.teacher_hidden = teacher_hidden
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_mult * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        # Which student layer each tap reads. Taking all 13 from the top forces one
        # representation to encode 13 different things, and the measured cost of that shows up
        # as a trough in the middle of the band. Spreading them over depth costs no parameters.
        if tap_depth:
            self.tap_from = [
                1 + round(k * (n_layers - 1) / max(n_taps - 1, 1)) for k in range(n_taps)
            ]
        else:
            self.tap_from = [n_layers] * n_taps
        if tap_rank:
            self.tap_down = nn.Linear(d_model, tap_rank, bias=False)
            self.taps = nn.ModuleList(nn.Linear(tap_rank, teacher_hidden) for _ in range(n_taps))
        else:
            self.tap_down = None
            self.taps = nn.ModuleList(nn.Linear(d_model, teacher_hidden) for _ in range(n_taps))
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids: Tensor, pad_mask: Tensor) -> Tensor:
        """ids [B, T] int64, pad_mask [B, T] True where padding.
        Returns [B, n_taps, T, teacher_hidden], matching the teacher's tapped states."""
        t = torch.arange(ids.shape[1], device=ids.device)
        h = self.embed(ids) * math.sqrt(self.d_model) + self.pos(t)[None]
        wanted = set(self.tap_from)
        at_depth: dict[int, Tensor] = {}
        for depth, layer in enumerate(self.layers, start=1):
            h = layer(h, src_key_padding_mask=pad_mask)
            if depth in wanted:
                at_depth[depth] = h
        out = []
        for k, tap in enumerate(self.taps):
            x = self.norm(at_depth[self.tap_from[k]])
            if self.tap_down is not None:
                x = self.tap_down(x)
            out.append(tap(x))
        return torch.stack(out, dim=1)

    def n_parameters(self) -> dict[str, int]:
        taps = sum(p.numel() for p in self.taps.parameters())
        if self.tap_down is not None:
            taps += sum(p.numel() for p in self.tap_down.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "taps": taps, "body": total - taps}
