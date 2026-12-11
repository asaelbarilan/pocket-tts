"""Backbone cross-attention semantic conditioning (Option A: text-prefix cross-attention).

An experimental, opt-in extension for Hebrew selected by `flow_lm.semantic_mode: cross_attn`
(see SEMANTIC_CONDITIONING.md).

Instead of collapsing frozen encoder states into the Layer-0 text embedding, the SentencePiece
lookup table enters the backbone untouched, and M gated cross-attention blocks (default 4 on
24L: after layers 2, 5, 13, 17) let the backbone's `text_tokens` slice query the frozen
encoder towers directly:

- **Option A (text-prefix only):** Only `text_tokens` positions cross-attend. During streaming
  autoregressive audio generation, cross-attention is bypassed completely (+0 ms/frame); audio
  frames read the enriched text representations through FlowLM's standard self-attention KV
  cache.
- **Per-depth layer mixing:** Each frozen encoder runs once per sentence over its tapped layer
  band (default 16..21 for DictaBERT, 19..24 for RenikudPlus). Each cross-attention block learns
  its own softmax weights over those layers.
- **Split-head parallel attention:** Attention heads are partitioned evenly across towers
  (8 heads DictaBERT + 8 heads RenikudPlus on a 16-head backbone) so ~133 character keys never
  compete with ~30 WordPiece keys inside one softmax.
- **2D Continuous SP-Interval RoPE + Containment Overlap Bias:** SentencePiece token t occupies
  [t, t+1] on a continuous clock tau; every encoder token j maps deterministically from its
  character span to [tau_start(j), tau_end(j)]. Rotating half of each head by tau_start and half
  by tau_end with wavelengths [0.25, 512] resolves arbitrary n:m mappings (both 1:m intra-token
  character order and n:1 multi-piece WordPieces) with exact shift-invariance and no boundary
  cliffs.
- **Flamingo gating:** Each (block, tower) output is scaled by `tanh(gate)` (initialized at 0)
  before a standard-initialized `out_proj`, guaranteeing bit-exact base-model identity at step 0
  and non-zero gradient on `gate` at step 0 (and all parameters from step 1).
- **Content-gated attention sink:** Each tower appends a zero-key learnable-value sink whose
  logit is predicted from pre-RoPE normalized queries, letting Latin, digits, or punctuation
  park attention mass position-invariantly.

Frozen encoders live outside the nn.Module tree (via `_EncoderSlot`), never entering
`state_dict`, the optimizer, EMA, or DDP. All trainable tensors live under
`flow_lm.semantic_fusion.*` for uniform checkpointing, LR scaling, and export.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import sentencepiece
import torch
from torch import nn
from torch.nn import functional as F

from pocket_tts.conditioners.semantic import (
    COMBINED,
    SemanticEncoder,
    _check_tokens,
    _EncoderSlot,
    _pop_stats,
    branch_names,
)
from pocket_tts.utils.config import SemanticConditionerConfig

# 2D Interval RoPE wavelength bounds (in SentencePiece token units).
# min_period=0.25 resolves up to ~4 characters inside one SP token; max_period=512 spans
# whole sentences/chunks smoothly.
INTERVAL_ROPE_MIN_PERIOD = 0.25
INTERVAL_ROPE_MAX_PERIOD = 512.0

# Hebrew niqqud, dagesh, shin/sin dots, and cantillation (same range as semantic_renikud._MARKS).
_HEBREW_DIACRITIC_RE = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")


def has_diacritics(text: str) -> bool:
    """True when `text` contains at least one Hebrew diacritic / niqqud mark (after NFD so
    Hebrew presentation forms like U+FB2A..U+FB4F are detected too)."""
    if not text:
        return False
    return _HEBREW_DIACRITIC_RE.search(unicodedata.normalize("NFD", text)) is not None


# ------------------------------------------------------------------------------------------
# Continuous SP-token clock (tau) alignment & 2D Interval RoPE
# ------------------------------------------------------------------------------------------


def _char_tau_intervals(
    text_len: int, sp_spans: Sequence[tuple[int, int]]
) -> tuple[list[float], list[float]]:
    """Map each character index c in [0, text_len) onto [char_start[c], char_end[c]] on the
    continuous SentencePiece token clock where SP token t occupies [t, t + 1].

    Consecutive SP tokens sharing an identical non-empty character span (multi-byte UTF-8
    byte-fallback pieces) share their combined token interval evenly.
    """
    char_start = [-1.0] * text_len
    char_end = [-1.0] * text_len
    i = 0
    n_sp = len(sp_spans)
    while i < n_sp:
        begin, end = sp_spans[i]
        if end <= begin:
            i += 1
            continue
        j = i + 1
        while j < n_sp and sp_spans[j] == (begin, end):
            j += 1
        span_t = float(j - i)
        span_c = float(end - begin)
        hi = min(end, text_len)
        for c in range(max(0, begin), hi):
            char_start[c] = i + (c - begin) * span_t / span_c
            char_end[c] = i + (c + 1 - begin) * span_t / span_c
        i = j
    return char_start, char_end


def build_tau_alignment(
    text: str, sp_spans: Sequence[tuple[int, int]], enc_spans: Sequence[tuple[int, int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute continuous SP-clock intervals and containment overlap for one sentence/encoder.

    Returns (all float32 except `valid` bool, on CPU):
      tau_start : [Ne] start on SP clock for each encoder token
      tau_end   : [Ne] end on SP clock for each encoder token
      valid     : [Ne] False for [UNK] / empty-span / unmapped tokens (masked out)
      overlap   : [Ls, Ne] containment overlap in [0, 1] between SP token t and encoder token j
      cover     : [Ls] 1.0 if SP token t overlaps at least one valid encoder token, else 0.0
    """
    num_sp = len(sp_spans)
    num_enc = len(enc_spans)
    if num_enc == 0:
        return (
            torch.zeros(0, dtype=torch.float32),
            torch.zeros(0, dtype=torch.float32),
            torch.zeros(0, dtype=torch.bool),
            torch.zeros(num_sp, 0, dtype=torch.float32),
            torch.zeros(num_sp, dtype=torch.float32),
        )

    text_len = len(text)
    char_start, char_end = _char_tau_intervals(text_len, sp_spans)

    # Track which characters are directly covered by an encoder token so trailing combining
    # marks (niqqud deleted/stripped by the encoder) extend only into uncovered marks.
    enc_owned = [False] * text_len
    for begin, end in enc_spans:
        if end > begin:
            for c in range(max(0, begin), min(end, text_len)):
                enc_owned[c] = True

    tau_s_list = [0.0] * num_enc
    tau_e_list = [0.0] * num_enc
    valid_list = [False] * num_enc
    for j, (begin, end) in enumerate(enc_spans):
        if end <= begin:
            continue
        ext_end = min(end, text_len)
        while (
            ext_end < text_len
            and not enc_owned[ext_end]
            and unicodedata.category(text[ext_end]).startswith("M")
        ):
            ext_end += 1
        lo = float("inf")
        hi = -1.0
        for c in range(max(0, begin), ext_end):
            cs = char_start[c]
            if cs >= 0.0:
                lo = min(lo, cs)
                hi = max(hi, char_end[c])
        if hi > lo:
            tau_s_list[j] = lo
            tau_e_list[j] = hi
            valid_list[j] = True

    tau_start = torch.tensor(tau_s_list, dtype=torch.float32)
    tau_end = torch.tensor(tau_e_list, dtype=torch.float32)
    valid = torch.tensor(valid_list, dtype=torch.bool)

    if num_sp == 0:
        return (
            tau_start,
            tau_end,
            valid,
            torch.zeros(0, num_enc, dtype=torch.float32),
            torch.zeros(0, dtype=torch.float32),
        )

    q_start = torch.arange(num_sp, dtype=torch.float32)
    q_end = q_start + 1.0
    inter = (
        torch.minimum(q_end[:, None], tau_end[None, :])
        - torch.maximum(q_start[:, None], tau_start[None, :])
    ).clamp(min=0.0)
    # Containment overlap: 1.0 both when a Renikud char sits inside SP token t (1:m) and when
    # SP token t sits inside a multi-piece DictaBERT WordPiece (n:1).
    enc_len = (tau_end - tau_start).clamp(min=1e-6)
    denom = torch.minimum(torch.ones_like(enc_len), enc_len)[None, :]
    overlap = (inter / denom).clamp(0.0, 1.0) * valid[None, :].to(torch.float32)
    cover = (overlap.max(dim=-1).values > 0.0).to(torch.float32)
    return tau_start, tau_end, valid, overlap, cover


def apply_interval_rope(
    x: torch.Tensor,
    tau_start: torch.Tensor,
    tau_end: torch.Tensor,
    min_period: float = INTERVAL_ROPE_MIN_PERIOD,
    max_period: float = INTERVAL_ROPE_MAX_PERIOD,
) -> torch.Tensor:
    """2D Continuous SP-Interval RoPE.

    Args:
        x:         [B, H, T, D] with D divisible by 4.
        tau_start: [B, T] continuous interval start coordinates.
        tau_end:   [B, T] continuous interval end coordinates.
    """
    dim = x.shape[-1]
    if dim % 4 != 0:
        raise ValueError(f"apply_interval_rope requires head_dim divisible by 4, got {dim}")
    if x.shape[2] == 0:
        return x
    half = dim // 2
    pairs = dim // 4
    if pairs == 1:
        freqs = torch.tensor([2.0 * math.pi / min_period], device=x.device, dtype=torch.float32)
    else:
        idx = torch.arange(pairs, device=x.device, dtype=torch.float32) / (pairs - 1)
        periods = min_period * (max_period / min_period) ** idx
        freqs = (2.0 * math.pi) / periods

    def _rotate(part: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        orig_dtype = part.dtype
        p = part.float().view(*part.shape[:-1], pairs, 2)
        pr, pi = p[..., 0], p[..., 1]
        angles = pos[:, None, :, None].float() * freqs[None, None, None, :]
        cos_a, sin_a = torch.cos(angles), torch.sin(angles)
        out = torch.stack([pr * cos_a - pi * sin_a, pr * sin_a + pi * cos_a], dim=-1)
        return out.reshape(part.shape).to(orig_dtype)

    return torch.cat([_rotate(x[..., :half], tau_start), _rotate(x[..., half:], tau_end)], dim=-1)


# ------------------------------------------------------------------------------------------
# Batched runtime context shared across all cross-attention hook depths
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _TowerContext:
    """Padded frozen-encoder outputs and tau geometry for one tower across a batch."""

    hidden_states: torch.Tensor  # [B, num_layers, Nmax, hidden_size], float32
    tau_start: torch.Tensor  # [B, Nmax], float32
    tau_end: torch.Tensor  # [B, Nmax], float32
    valid: torch.Tensor  # [B, Nmax], bool
    overlap: torch.Tensor  # [B, Lmax, Nmax], float32
    cover: torch.Tensor  # [B, Lmax], float32


@dataclass(frozen=True)
class SemanticCrossAttnContext:
    """Per-forward-pass semantic tower states passed through StreamingTransformer.forward."""

    towers: tuple[_TowerContext, ...]
    text_starts: torch.Tensor  # [B] long: where text_tokens begin in backbone tensor x
    text_lens: torch.Tensor  # [B] long: valid text token count per row (0 when CFG-dropped)
    max_text_len: int  # Lmax >= 1
    q_start: torch.Tensor  # [B, Lmax] float32: [0, 1, ..., Lmax-1]
    q_end: torch.Tensor  # [B, Lmax] float32: [1, 2, ..., Lmax]
    is_full_sequence: bool  # True when x IS text_tokens (B=1 streaming text prompt fast path)


# ------------------------------------------------------------------------------------------
# Cross-attention modules (per-depth layer mix + split-head attention + Flamingo gate)
# ------------------------------------------------------------------------------------------


class _TowerCrossAttn(nn.Module):
    """One semantic tower's adapter inside a single cross-attention depth block."""

    def __init__(
        self, config: SemanticConditionerConfig, d_model: int, num_heads: int, head_dim: int
    ):
        super().__init__()
        self.layers = list(range(config.first_layer, config.last_layer + 1))
        self.num_heads = num_heads
        self.head_dim = head_dim
        hidden = config.hidden_size

        # Per-depth learned softmax layer mix (uniform at init) + LayerNorm.
        self.mix_logits = nn.Parameter(torch.zeros(len(self.layers)))
        self.kv_norm = nn.LayerNorm(hidden, eps=1e-5)
        self.kv_proj = nn.Linear(hidden, 2 * num_heads * head_dim, bias=False)

        # Position-invariant, content-gated attention sink: zero key, learnable value, and a
        # per-query/per-head sink logit predicted from pre-RoPE normalized query hidden states.
        self.v_sink = nn.Parameter(torch.zeros(num_heads, head_dim))
        self.sink_proj = nn.Linear(d_model, num_heads)
        nn.init.zeros_(self.sink_proj.weight)
        nn.init.zeros_(self.sink_proj.bias)

        # Per-head containment overlap bias: half local (sharp step-0 alignment), half global.
        init_beta = torch.zeros(num_heads, dtype=torch.float32)
        local_heads = max(1, num_heads // 2)
        init_beta[:local_heads] = 2.0
        self.overlap_beta = nn.Parameter(init_beta)

        # Flamingo-style zero-initialized scalar gate: tanh(0) == 0 at init -> bit-exact base
        # model on step 0, with non-zero dL/dgate on step 0 because out_proj is non-zero.
        self.gate = nn.Parameter(torch.zeros(()))

    def attend(
        self,
        q_in: torch.Tensor,
        q_heads: torch.Tensor,
        q_start: torch.Tensor,
        q_end: torch.Tensor,
        tower_ctx: _TowerContext,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend this tower's dedicated head slice to its frozen encoder states.

        Args:
            q_in:    [B, Lmax, d_model] normalized query hidden states (pre-RoPE, for sink_proj)
            q_heads: [B, H_k, Lmax, head_dim] unrotated query heads for this tower
        Returns:
            gated_out: [B, Lmax, H_k * head_dim] scaled by tanh(gate)
            gate_val:  scalar tensor tanh(gate)
        """
        bsz, num_heads, lmax, head_dim = q_heads.shape
        q_rot = apply_interval_rope(q_heads, q_start, q_end)

        hidden = tower_ctx.hidden_states  # [B, num_layers, Nmax, hidden_size]
        nmax = hidden.shape[2]
        # Per-layer non-affine LayerNorm -> softmax mix -> affine kv_norm (float32 for stability).
        normed = F.layer_norm(hidden.float(), (hidden.shape[-1],))
        weights = torch.softmax(self.mix_logits.float(), dim=0)
        mixed = (weights[None, :, None, None] * normed).sum(dim=1)
        mixed = self.kv_norm(mixed).to(q_rot.dtype)

        kv = self.kv_proj(mixed).view(bsz, nmax, 2, num_heads, head_dim)
        k_tok = kv[:, :, 0].transpose(1, 2)  # [B, H_k, Nmax, head_dim]
        v_tok = kv[:, :, 1].transpose(1, 2)
        k_tok = apply_interval_rope(k_tok, tower_ctx.tau_start, tower_ctx.tau_end)

        # Append position-invariant sink column (zero key + learnable value).
        k_sink = k_tok.new_zeros(bsz, num_heads, 1, head_dim)
        v_sink = self.v_sink.to(v_tok.dtype)[None, :, None, :].expand(bsz, num_heads, 1, head_dim)
        k_full = torch.cat([k_tok, k_sink], dim=2)
        v_full = torch.cat([v_tok, v_sink], dim=2)

        # Additive attention bias: overlap bias on valid encoder tokens, -inf on invalid/pad,
        # content-gated sink logit on the sink column (always valid -> never all -inf).
        beta = self.overlap_beta.float()[None, :, None, None]
        tok_bias = beta * tower_ctx.overlap[:, None, :, :]
        tok_bias = tok_bias.masked_fill(~tower_ctx.valid[:, None, None, :], float("-inf"))
        sink_logit = self.sink_proj(q_in).float().transpose(1, 2).unsqueeze(-1)
        attn_bias = torch.cat([tok_bias, sink_logit], dim=-1).to(q_rot.dtype)

        out = F.scaled_dot_product_attention(
            q_rot, k_full, v_full, attn_mask=attn_bias, dropout_p=0.0
        )
        out = out.transpose(1, 2).reshape(bsz, lmax, num_heads * head_dim)
        gate_val = torch.tanh(self.gate)
        return gate_val.to(out.dtype) * out, gate_val


class SemanticCrossAttentionBlock(nn.Module):
    """One backbone cross-attention insertion point (split-head across semantic towers)."""

    def __init__(
        self,
        configs: Sequence[SemanticConditionerConfig],
        names: Sequence[str],
        d_model: int,
        num_heads: int,
        layer_idx: int,
    ):
        super().__init__()
        num_towers = len(configs)
        if num_heads % num_towers != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by number of semantic towers "
                f"({num_towers})"
            )
        head_dim = d_model // num_heads
        if d_model % num_heads != 0 or head_dim % 4 != 0:
            raise ValueError(
                f"d_model ({d_model}) / num_heads ({num_heads}) must be an integer divisible by 4"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.heads_per_tower = num_heads // num_towers
        self.layer_idx = layer_idx
        self.names = list(names)

        self.q_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.towers = nn.ModuleList(
            _TowerCrossAttn(cfg, d_model, self.heads_per_tower, head_dim) for cfg in configs
        )
        # Standard non-zero initialization so Flamingo tanh(gate) gets non-zero gradients at step 0.
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.__dict__["_last_stats"] = None

    def forward(self, x: torch.Tensor, ctx: SemanticCrossAttnContext) -> torch.Tensor:
        """Apply split-head cross-attention to the `text_tokens` slice of `x` ([B, S, D])."""
        bsz, seq_len, _ = x.shape
        lmax = ctx.max_text_len
        full_seq = ctx.is_full_sequence and seq_len == lmax

        if full_seq:
            x_text = x
            tmask = None
        else:
            rows = torch.arange(bsz, device=x.device)
            offs = torch.arange(lmax, device=x.device)
            tpos = (ctx.text_starts[:, None] + offs[None, :]).clamp(0, seq_len - 1)
            tmask = offs[None, :] < ctx.text_lens[:, None]  # [B, Lmax]
            x_text = x[rows[:, None], tpos]  # [B, Lmax, D]

        q_in = self.q_norm(x_text)
        q_all = self.q_proj(q_in).view(bsz, lmax, self.num_heads, self.head_dim).transpose(1, 2)

        gated_parts: list[torch.Tensor] = []
        gate_vals: list[torch.Tensor] = []
        h_step = self.heads_per_tower
        for k, tower in enumerate(self.towers):
            q_k = q_all[:, k * h_step : (k + 1) * h_step]
            gated_k, gate_val = tower.attend(q_in, q_k, ctx.q_start, ctx.q_end, ctx.towers[k])
            gated_parts.append(gated_k)
            gate_vals.append(gate_val)

        delta = self.out_proj(torch.cat(gated_parts, dim=-1))

        if self.training:
            self._record_stats(x_text, gated_parts, gate_vals, tmask)

        if full_seq:
            return x + delta

        delta_full = x.new_zeros(x.shape)
        delta_full[rows[:, None].expand(-1, lmax)[tmask], tpos[tmask]] = delta[tmask]
        # Zero-weighted touch keeps every block parameter in autograd even if every row in a
        # rank's batch dropped text under CFG dropout (DDP find_unused_parameters=False).
        return x + delta_full + 0.0 * delta.sum()

    def _record_stats(
        self,
        x_text: torch.Tensor,
        gated_parts: list[torch.Tensor],
        gate_vals: list[torch.Tensor],
        tmask: torch.Tensor | None,
    ) -> None:
        with torch.no_grad():
            stats: dict[str, torch.Tensor] = {}
            x_det = x_text.detach().float()
            scale = x_det.norm(dim=-1).clamp(min=1e-6)  # [B, Lmax]
            has_valid = True if tmask is None else bool(tmask.any())
            c_step = self.heads_per_tower * self.head_dim
            out_w = self.out_proj.weight.detach().float()
            for k, name in enumerate(self.names):
                gv = gate_vals[k].detach().float()
                stats[f"xattn_gate_l{self.layer_idx}_{name}"] = gv
                stats[f"_gate_abs_{name}"] = gv.abs()
                if has_valid:
                    part_w = out_w[:, k * c_step : (k + 1) * c_step]
                    contrib_vec = F.linear(gated_parts[k].detach().float(), part_w)
                    ratio = contrib_vec.norm(dim=-1) / scale
                    contrib = ratio.mean() if tmask is None else ratio[tmask].mean()
                else:
                    contrib = x_det.new_zeros(())
                stats[f"xattn_contrib_l{self.layer_idx}_{name}"] = contrib
                stats[f"_contrib_{name}"] = contrib
            self.__dict__["_last_stats"] = stats


# ------------------------------------------------------------------------------------------
# Top-level conditioner registered at `flow_lm.semantic_fusion`
# ------------------------------------------------------------------------------------------


class SemanticCrossAttentionConditioner(_EncoderSlot, nn.Module):
    """Frozen parallel semantic towers + M backbone cross-attention blocks.

    Attached at `flow_lm.semantic_fusion` when `flow_lm.semantic_mode == "cross_attn"`, so all
    trainable tensors live under `flow_lm.semantic_fusion.*` and reuse existing checkpointing,
    encoder-store loading, EMA, and optimizer LR scaling.
    """

    mode = "cross_attn"

    def __init__(
        self,
        configs: Sequence[SemanticConditionerConfig],
        d_model: int,
        num_heads: int,
        cross_attn_layers: Sequence[int],
    ):
        super().__init__()
        if not configs:
            raise ValueError("SemanticCrossAttentionConditioner needs at least one encoder")
        if not cross_attn_layers:
            raise ValueError("SemanticCrossAttentionConditioner needs at least one hook layer")
        self.configs = list(configs)
        self.names = branch_names(self.configs)
        self.hook_layers = list(cross_attn_layers)
        self.d_model = d_model
        self.num_heads = num_heads
        self.blocks = nn.ModuleList(
            SemanticCrossAttentionBlock(self.configs, self.names, d_model, num_heads, layer_idx)
            for layer_idx in self.hook_layers
        )
        # Plain attributes outside the module tree (see _EncoderSlot).
        self.__dict__["_encoders"] = [None] * len(self.configs)
        self.__dict__["_stats"] = []

    @property
    def config(self) -> SemanticConditionerConfig:
        if len(self.configs) != 1:
            raise AttributeError("multi-encoder conditioner has `.configs`, not `.config`")
        return self.configs[0]

    @property
    def encoder(self) -> SemanticEncoder:
        if len(self.configs) != 1:
            raise AttributeError("multi-encoder conditioner has `.encoders`, not `.encoder`")
        self.load_encoder()
        return self._encoders[0]

    @property
    def encoders(self) -> list[SemanticEncoder]:
        self.load_encoder()
        return list(self._encoders)

    def set_encoder(self, encoder: SemanticEncoder) -> None:
        if len(self.configs) != 1:
            raise ValueError(f"{len(self.configs)} encoders configured; use set_encoders")
        self._check_fits(encoder, self.configs[0])
        self.__dict__["_encoders"] = [encoder]

    def set_encoders(self, encoders: Sequence[SemanticEncoder]) -> None:
        if len(encoders) != len(self.configs):
            raise ValueError(f"{len(self.configs)} encoders configured, got {len(encoders)}")
        for encoder, config in zip(encoders, self.configs, strict=True):
            self._check_fits(encoder, config)
        self.__dict__["_encoders"] = list(encoders)

    def load_encoder(self, source: str | Path | Sequence[str | Path | None] | None = None) -> None:
        """Load all pinned frozen encoders now (otherwise loaded on first use)."""
        if all(e is not None for e in self._encoders):
            return
        if source is None:
            dirs: list[str | Path | None] = [None] * len(self.configs)
        elif isinstance(source, str | Path):
            if len(self.configs) != 1:
                raise ValueError(
                    f"cross-attention semantic conditioning has {len(self.configs)} encoders: "
                    "semantic_encoder_dir needs one directory per encoder, in config order"
                )
            dirs = [source]
        else:
            if len(source) != len(self.configs):
                raise ValueError(
                    f"cross-attention semantic conditioning has {len(self.configs)} encoders: "
                    "semantic_encoder_dir needs one directory per encoder, in config order"
                )
            dirs = list(source)
        self.set_encoders(
            [
                existing if existing is not None else self._build_encoder(cfg, directory)
                for existing, cfg, directory in zip(self._encoders, self.configs, dirs, strict=True)
            ]
        )

    def identity(self) -> dict:
        if len(self.configs) == 1:
            base = dict(self.configs[0].identity())
        else:
            base = {"encoder": COMBINED, "encoders": [c.identity() for c in self.configs]}
        base["mode"] = self.mode
        base["cross_attn_layers"] = list(self.hook_layers)
        return base

    def cross_attn_hooks(self) -> dict[int, SemanticCrossAttentionBlock]:
        """Mapping from 0-based backbone layer index -> cross-attention block to run after it."""
        return {
            layer_idx: block for layer_idx, block in zip(self.hook_layers, self.blocks, strict=True)
        }

    def prepare_context(
        self,
        texts: Sequence[str] | None,
        tokens: Sequence[torch.Tensor],
        text_starts: torch.Tensor,
        text_lens: torch.Tensor,
        sp: sentencepiece.SentencePieceProcessor,
        device: torch.device,
        is_full_sequence: bool = False,
        tower_drop_mask: Mapping[str, torch.Tensor] | None = None,
    ) -> SemanticCrossAttnContext:
        """Run each frozen encoder once per row and build the shared batched tau-aligned context.

        `tower_drop_mask` (training only): optional mapping from encoder name (e.g.
        `"renikud_plus"`) to a `[B]` bool tensor; rows where True skip that tower's encoder input
        so all query heads for that tower attend exclusively to the position-invariant sink.
        """
        if texts is None or len(texts) != len(tokens):
            raise ValueError(
                "semantic conditioning needs the text of every row (texts=...), "
                f"got {None if texts is None else len(texts)} for {len(tokens)} rows"
            )
        bsz = len(tokens)
        if bsz == 0:
            raise ValueError("prepare_context requires at least one row")

        # Validate that every row's tokens match sp.encode(text) and extract SP char spans.
        sp_spans_batch: list[list[tuple[int, int]]] = []
        row_lens: list[int] = []
        for text, row_tokens in zip(texts, tokens, strict=True):
            flat = row_tokens.reshape(-1)
            dummy_es = torch.empty((flat.shape[0], 1))
            sp_spans_batch.append(_check_tokens(text, flat, dummy_es, sp))
            row_lens.append(flat.shape[0])
        lmax = max(row_lens)
        if lmax == 0:
            raise ValueError("semantic cross-attention received empty text tokens for every row")

        encoders = self.encoders
        tower_contexts: list[_TowerContext] = []
        applied_drops: dict[str, torch.Tensor] = {}
        for k, (cfg, encoder) in enumerate(zip(self.configs, encoders, strict=True)):
            layers = list(range(cfg.first_layer, cfg.last_layer + 1))
            drop_col: torch.Tensor | None = None
            if tower_drop_mask is not None:
                drop_col = tower_drop_mask.get(cfg.encoder)
                if drop_col is None:
                    drop_col = tower_drop_mask.get(self.names[k])
                if drop_col is not None:
                    if drop_col.shape != (bsz,):
                        raise ValueError(
                            f"tower_drop_mask[{cfg.encoder!r}] must have shape ({bsz},), "
                            f"got {tuple(drop_col.shape)}"
                        )
                    applied_drops[self.names[k]] = drop_col.to(dtype=torch.bool)
            per_row_hidden: list[torch.Tensor] = []
            per_row_ts: list[torch.Tensor] = []
            per_row_te: list[torch.Tensor] = []
            per_row_val: list[torch.Tensor] = []
            per_row_ov: list[torch.Tensor] = []
            per_row_cov: list[torch.Tensor] = []
            for b, (text, sp_spans) in enumerate(zip(texts, sp_spans_batch, strict=True)):
                if drop_col is not None and bool(drop_col[b]):
                    h = torch.zeros(
                        (len(layers), 0, cfg.hidden_size), dtype=torch.float32, device=device
                    )
                    ts = torch.zeros(0, dtype=torch.float32)
                    te = torch.zeros(0, dtype=torch.float32)
                    val = torch.zeros(0, dtype=torch.bool)
                    ov = torch.zeros((row_lens[b], 0), dtype=torch.float32)
                    cov = torch.zeros(row_lens[b], dtype=torch.float32)
                else:
                    d_ids, d_spans = encoder.tokenize(text)
                    h = encoder.encode(d_ids, layers, device).float()  # [L_band, Ne, H]
                    ts, te, val, ov, cov = build_tau_alignment(text, sp_spans, d_spans)
                per_row_hidden.append(h)
                per_row_ts.append(ts)
                per_row_te.append(te)
                per_row_val.append(val)
                per_row_ov.append(ov)
                per_row_cov.append(cov)

            nmax = max(h.shape[1] for h in per_row_hidden)
            h_pad = torch.zeros(
                (bsz, len(layers), nmax, cfg.hidden_size), dtype=torch.float32, device=device
            )
            ts_pad = torch.zeros((bsz, nmax), dtype=torch.float32)
            te_pad = torch.zeros((bsz, nmax), dtype=torch.float32)
            val_pad = torch.zeros((bsz, nmax), dtype=torch.bool)
            ov_pad = torch.zeros((bsz, lmax, nmax), dtype=torch.float32)
            cov_pad = torch.zeros((bsz, lmax), dtype=torch.float32)
            for b in range(bsz):
                ne = per_row_hidden[b].shape[1]
                ls = row_lens[b]
                if ne > 0:
                    h_pad[b, :, :ne] = per_row_hidden[b]
                    ts_pad[b, :ne] = per_row_ts[b]
                    te_pad[b, :ne] = per_row_te[b]
                    val_pad[b, :ne] = per_row_val[b]
                    ov_pad[b, :ls, :ne] = per_row_ov[b]
                if ls > 0:
                    cov_pad[b, :ls] = per_row_cov[b]

            tower_contexts.append(
                _TowerContext(
                    hidden_states=h_pad,
                    tau_start=ts_pad.to(device),
                    tau_end=te_pad.to(device),
                    valid=val_pad.to(device),
                    overlap=ov_pad.to(device),
                    cover=cov_pad.to(device),
                )
            )

        q_start = torch.arange(lmax, dtype=torch.float32, device=device)[None, :].expand(bsz, -1)
        q_end = q_start + 1.0
        ctx = SemanticCrossAttnContext(
            towers=tuple(tower_contexts),
            text_starts=text_starts.to(device=device, dtype=torch.long),
            text_lens=text_lens.to(device=device, dtype=torch.long),
            max_text_len=lmax,
            q_start=q_start,
            q_end=q_end,
            is_full_sequence=is_full_sequence,
        )
        if self.training:
            self.__dict__["_pending_cover"] = self._compute_cover_stats(
                ctx, row_lens, texts=texts, applied_drops=applied_drops
            )
        return ctx

    def _compute_cover_stats(
        self,
        ctx: SemanticCrossAttnContext,
        row_lens: list[int],
        *,
        texts: Sequence[str] | None = None,
        applied_drops: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            lmax = ctx.max_text_len
            dev = ctx.q_start.device
            row_mask = (
                torch.arange(lmax, device=dev)[None, :]
                < torch.tensor(row_lens, device=dev)[:, None]
            )
            covers: list[torch.Tensor] = []
            out: dict[str, torch.Tensor] = {}
            for k, name in enumerate(self.names):
                c = ctx.towers[k].cover[row_mask].mean()
                covers.append(c)
                if len(self.names) > 1:
                    out[f"cover_{name}"] = c
            out["cover"] = torch.stack(covers).mean()
            if texts:
                out["nikud_row_frac"] = torch.tensor(
                    sum(has_diacritics(t) for t in texts) / len(texts),
                    device=dev,
                    dtype=torch.float32,
                )
            if applied_drops:
                for name, mask in applied_drops.items():
                    out[f"drop_{name}"] = mask.float().mean().to(dev)
            return out

    def collect_block_stats(self) -> None:
        """Snapshot per-block cross-attention stats after a training backbone pass."""
        if not self.training:
            return
        record: dict[str, torch.Tensor] = {}
        pending_cover = self.__dict__.pop("_pending_cover", None)
        if pending_cover is not None:
            record.update(pending_cover)

        per_tower_gates: dict[str, list[torch.Tensor]] = {n: [] for n in self.names}
        per_tower_contribs: dict[str, list[torch.Tensor]] = {n: [] for n in self.names}
        for block in self.blocks:
            bstats = block.__dict__.pop("_last_stats", None)
            if not bstats:
                continue
            for k, v in bstats.items():
                if k.startswith("_gate_abs_"):
                    per_tower_gates[k.removeprefix("_gate_abs_")].append(v)
                elif k.startswith("_contrib_"):
                    per_tower_contribs[k.removeprefix("_contrib_")].append(v)
                else:
                    record[k] = v

        all_gates: list[torch.Tensor] = []
        for name in self.names:
            if per_tower_gates[name]:
                mean_g = torch.stack(per_tower_gates[name]).mean()
                all_gates.append(mean_g)
                if len(self.names) > 1:
                    record[f"gate_{name}"] = mean_g
            if per_tower_contribs[name]:
                mean_c = torch.stack(per_tower_contribs[name]).mean()
                record[f"contrib_{name}"] = mean_c
        if all_gates:
            record["gate"] = torch.stack(all_gates).mean()
        if record:
            self._stats.append(record)

    def pop_stats(self) -> dict[str, torch.Tensor]:
        """Aggregate `semantic_*` metrics recorded during training passes since the last call."""
        self.collect_block_stats()
        return _pop_stats(self)
