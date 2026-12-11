"""Backbone cross-attention semantic conditioning (`semantic_mode: cross_attn`).

CPU-only unit and integration tests using fake encoders (word-level DictaBERT-like and
char-level RenikudPlus-like) and an in-memory SentencePiece tokenizer.
"""

import copy
import queue
from pathlib import Path

import pytest
import safetensors.torch
import torch
from torch import nn

from pocket_tts.conditioners.semantic import (
    SemanticEncoder,
    build_semantic_fusion,
    check_encoder_record,
    encoder_metadata,
    encoder_record,
    load_state_dict_allowing_semantic,
    read_encoder_record,
)
from pocket_tts.conditioners.semantic_cross_attn import (
    SemanticCrossAttentionConditioner,
    apply_interval_rope,
    build_tau_alignment,
)
from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.models.tts_model import TTSModel
from pocket_tts.modules.mlp import SimpleMLPAdaLN
from pocket_tts.modules.stateful_module import init_states
from pocket_tts.modules.transformer import StreamingTransformer
from pocket_tts.utils.config import (
    CONFIGS_DIR,
    FlowLMConfig,
    SemanticConditionerConfig,
    SemanticSections,
    default_cross_attn_layers,
    load_config,
)
from tests.test_semantic_conditioning import (
    CORPUS,
    DIM,
    HIDDEN,
    LDIM,
    FakeEncoder,
    SPConditioner,
    combined_configs,
    make_sp,
    small_config,
)
from training.args import TrainArgs
from training.checkpointing import EMA, load_checkpoint, save_checkpoint
from training.modules.builders import load_model_config
from training.modules.model import TrainableTTS
from training.modules.samplers import build_flow
from training.modules.utils import stamp_state_names
from training.train_utils import optimizer_param_groups

XATTN_HEADS = 4  # head_dim = 32 / 4 = 8 (divisible by 4); 2 heads per tower when dual-encoder
XATTN_LAYERS = 6
XATTN_HOOKS = [0, 1, 3, 4]  # leaves layer 5 after the last hook so audio tokens read text updates


class FakeCharEncoder(SemanticEncoder):
    """Character-level encoder mimicking RenikudPlus (1 token per non-niqqud char)."""

    num_layers = 4

    def __init__(self, salt: int = 100, hidden: int = HIDDEN + 8):
        self.calls = 0
        self.salt = salt
        self.hidden_size = hidden

    def tokenize(self, text: str):
        ids, spans = [], []
        for idx, ch in enumerate(text):
            if 0x0591 <= ord(ch) <= 0x05C7:
                continue  # deleted niqqud like RenikudPlus
            ids.append(ord(ch) % 251)
            spans.append((idx, idx + 1))
        return ids, spans

    def encode(self, ids, layers, device):
        self.calls += 1
        out = torch.zeros(len(layers), len(ids), self.hidden_size, device=device)
        for li, layer in enumerate(layers):
            for pos, token in enumerate(ids):
                g = torch.Generator().manual_seed(token * 97 + pos * 13 + layer + self.salt)
                out[li, pos] = torch.randn(self.hidden_size, generator=g)
        return out


@pytest.fixture(scope="module")
def sp():
    return make_sp()


def make_flow_lm(
    sp,
    configs: list[SemanticConditionerConfig] | None,
    *,
    mode: str = "cross_attn",
    hook_layers: list[int] | None = None,
) -> FlowLMModel:
    torch.manual_seed(0)
    fusion = None
    if configs is not None:
        if mode == "cross_attn":
            fusion = build_semantic_fusion(
                configs,
                DIM,
                mode="cross_attn",
                num_heads=XATTN_HEADS,
                cross_attn_layers=hook_layers or XATTN_HOOKS,
            )
            encs = [
                FakeCharEncoder(salt=100 * k, hidden=c.hidden_size)
                if c.encoder == "renikud_plus"
                else FakeEncoder(salt=100 * k, hidden=c.hidden_size)
                for k, c in enumerate(configs)
            ]
            fusion.set_encoders(encs)
        else:
            fusion = build_semantic_fusion(configs, DIM, mode="fusion")
            encs = [FakeEncoder(salt=100 * k, hidden=c.hidden_size) for k, c in enumerate(configs)]
            if len(encs) == 1:
                fusion.set_encoder(encs[0])
            else:
                fusion.set_encoders(encs)

    torch.manual_seed(1)
    model = FlowLMModel(
        conditioner=SPConditioner(sp, DIM),
        flow_net=SimpleMLPAdaLN(LDIM, 16, LDIM, DIM, 2, 2),
        transformer=StreamingTransformer(
            d_model=DIM, num_heads=XATTN_HEADS, num_layers=XATTN_LAYERS, dim_feedforward=64
        ),
        dim=DIM,
        ldim=LDIM,
        insert_bos_before_voice=True,
        semantic_fusion=fusion,
    )
    model.speaker_proj_weight = nn.Parameter(torch.randn(DIM, LDIM) * 0.1)
    return model


def make_trainable(
    sp,
    configs: list[SemanticConditionerConfig] | None,
    *,
    mode: str = "cross_attn",
    hook_layers: list[int] | None = None,
    text_dropout: float = 0.0,
) -> TrainableTTS:
    args = TrainArgs()
    args.flow_batch_multiplier = 2
    args.text_dropout = text_dropout
    args.voice_dropout = 0.0
    return TrainableTTS(
        make_flow_lm(sp, configs, mode=mode, hook_layers=hook_layers), build_flow("lsd"), args
    )


def make_batch(sp, texts=None):
    texts = texts or CORPUS[:3]
    torch.manual_seed(3)
    tokens = [torch.tensor(sp.encode(t)) for t in texts]
    bsz = len(texts)
    latents = torch.randn(bsz, 9, LDIM)
    mask = torch.arange(9)[None, :] < torch.tensor([9 - i for i in range(bsz)])[:, None]
    voice = torch.randn(bsz, 4, LDIM)
    return latents, mask, tokens, voice


# -------------------------------------------------------------------------- tau alignment


def test_tau_alignment_1_to_m_and_n_to_1_and_niqqud():
    # 1:m — single 4-char SP token covered by 4 Renikud char tokens
    text = "הספר"
    sp_spans = [(0, 4)]
    rk_spans = [(0, 1), (1, 2), (2, 3), (3, 4)]
    ts, te, valid, overlap, cover = build_tau_alignment(text, sp_spans, rk_spans)
    assert valid.all()
    torch.testing.assert_close(ts, torch.tensor([0.0, 0.25, 0.5, 0.75]))
    torch.testing.assert_close(te, torch.tensor([0.25, 0.5, 0.75, 1.0]))
    torch.testing.assert_close(overlap, torch.ones(1, 4))
    torch.testing.assert_close(cover, torch.ones(1))

    # n:1 — 3 SP pieces covered by 1 DictaBERT WordPiece
    text2 = "והספרים"
    sp_spans2 = [(0, 2), (2, 5), (5, 7)]
    db_spans2 = [(0, 7)]
    ts2, te2, valid2, overlap2, cover2 = build_tau_alignment(text2, sp_spans2, db_spans2)
    assert valid2.all()
    torch.testing.assert_close(ts2, torch.tensor([0.0]))
    torch.testing.assert_close(te2, torch.tensor([3.0]))
    torch.testing.assert_close(overlap2, torch.ones(3, 1))
    torch.testing.assert_close(cover2, torch.ones(3))

    # Niqqud: Renikud deletes combining marks; trailing marks extend into the base letter's tau span
    text3 = "אַתְּ"  # 0:א, 1:patah, 2:ת, 3:dagesh, 4:sheva
    sp_spans3 = [(0, 5)]
    rk_spans3 = [(0, 1), (2, 3)]
    ts3, te3, valid3, overlap3, _ = build_tau_alignment(text3, sp_spans3, rk_spans3)
    assert valid3.all()
    torch.testing.assert_close(ts3, torch.tensor([0.0, 0.4]))
    torch.testing.assert_close(te3, torch.tensor([0.4, 1.0]))
    torch.testing.assert_close(overlap3, torch.ones(1, 2))

    # UNK / empty spans are masked out (valid=False, overlap=0)
    _, _, valid4, overlap4, cover4 = build_tau_alignment("ab", [(0, 1), (1, 2)], [(0, 0), (1, 2)])
    assert valid4.tolist() == [False, True]
    torch.testing.assert_close(overlap4, torch.tensor([[0.0, 0.0], [0.0, 1.0]]))
    torch.testing.assert_close(cover4, torch.tensor([0.0, 1.0]))


def test_interval_rope_shift_invariance_and_subtoken_resolution():
    torch.manual_seed(7)
    q = torch.randn(1, 2, 3, 16)
    k = torch.randn(1, 2, 4, 16)
    q_s = torch.tensor([[0.0, 1.0, 2.0]])
    q_e = q_s + 1.0
    k_s = torch.tensor([[0.0, 0.25, 0.5, 0.75]])
    k_e = torch.tensor([[0.25, 0.5, 0.75, 1.0]])

    # Exact shift invariance: adding any constant shift c leaves all Q·K scores unchanged.
    base_scores = torch.einsum(
        "bhqd,bhkd->bhqk", apply_interval_rope(q, q_s, q_e), apply_interval_rope(k, k_s, k_e)
    )
    shifted_scores = torch.einsum(
        "bhqd,bhkd->bhqk",
        apply_interval_rope(q, q_s + 37.5, q_e + 37.5),
        apply_interval_rope(k, k_s + 37.5, k_e + 37.5),
    )
    torch.testing.assert_close(base_scores, shifted_scores, atol=1e-4, rtol=1e-4)

    # Identical key vectors at 4 sub-positions inside SP token 0 produce 4 distinct scores
    # for a generic query (confirming intra-token character order is preserved).
    k_same = torch.ones(1, 1, 4, 16)
    q_generic = torch.randn(1, 1, 1, 16)
    scores_sub = torch.einsum(
        "bhqd,bhkd->bhqk",
        apply_interval_rope(q_generic, torch.tensor([[0.0]]), torch.tensor([[1.0]])),
        apply_interval_rope(k_same, k_s, k_e),
    )[0, 0, 0]
    assert len({round(v, 4) for v in scores_sub.tolist()}) == 4


# -------------------------------------------------------------------- config validation


def test_cross_attn_config_defaults_and_validation():
    # Default layer bands in cross_attn mode: DictaBERT 16..21, RenikudPlus 19..24.
    sec = SemanticSections(
        semantic_mode="cross_attn",
        semantic_conditioners=[{"encoder": "dictabert"}, {"encoder": "renikud_plus"}],
    )
    assert (sec.semantic_encoders[0].first_layer, sec.semantic_encoders[0].last_layer) == (16, 21)
    assert (sec.semantic_encoders[1].first_layer, sec.semantic_encoders[1].last_layer) == (19, 24)

    # Explicit bands override defaults.
    sec_explicit = SemanticSections(
        semantic_mode="cross_attn",
        semantic_conditioners=[
            {"encoder": "dictabert", "first_layer": 12, "last_layer": 18},
            {"encoder": "renikud_plus", "first_layer": 20, "last_layer": 24},
        ],
    )
    assert (
        sec_explicit.semantic_encoders[0].first_layer,
        sec_explicit.semantic_encoders[0].last_layer,
    ) == (12, 18)
    assert (
        sec_explicit.semantic_encoders[1].first_layer,
        sec_explicit.semantic_encoders[1].last_layer,
    ) == (20, 24)

    # Default hook layers: [2, 5, 13, 17] on 24L, proportional 2-lower + 2-mid-high elsewhere.
    assert default_cross_attn_layers(24) == [2, 5, 13, 17]
    assert default_cross_attn_layers(6) == [0, 1, 3, 4]

    # Shipped example YAML validates cleanly.
    cfg = load_config(CONFIGS_DIR / "hebrew_semantic_cross_attn.yaml")
    assert cfg.flow_lm.semantic_mode == "cross_attn"
    assert cfg.flow_lm.cross_attn_layers == [2, 5, 13, 17]
    assert len(cfg.flow_lm.semantic_encoders) == 2

    # Training example YAML loads cleanly via load_args.
    from training.args import load_args

    train_cfg_path = (
        Path(__file__).resolve().parents[1]
        / "training"
        / "configs"
        / "finetune_hebrew_semantic_cross_attn_90k.yaml"
    )
    train_args = load_args(train_cfg_path)
    assert train_args.semantic_mode == "cross_attn"
    assert train_args.cross_attn_layers == [2, 5, 8, 12]
    assert len(train_args.semantic_conditioners) == 2
    assert (
        train_args.semantic_conditioners[0]["first_layer"],
        train_args.semantic_conditioners[0]["last_layer"],
    ) == (12, 18)
    assert (
        train_args.semantic_conditioners[1]["first_layer"],
        train_args.semantic_conditioners[1]["last_layer"],
    ) == (19, 24)
    assert train_args.data.nikud_target_prob == 0.2
    assert train_args.data.nikud_full_prob == 0.5
    assert train_args.data.nikud_word_prob == 0.5
    assert train_args.nikud_renikud_dropout == 0.25

    semcross_03_path = (
        Path(__file__).resolve().parents[1]
        / "training"
        / "configs"
        / "finetune_hebrew_semcross_03_120k_numeric20.yaml"
    )
    semcross_03 = load_args(semcross_03_path)
    assert semcross_03.semantic_mode == "cross_attn"
    assert semcross_03.cross_attn_layers == [2, 5, 8, 12]
    assert (
        semcross_03.semantic_conditioners[0]["first_layer"],
        semcross_03.semantic_conditioners[0]["last_layer"],
    ) == (12, 18)
    assert (
        semcross_03.semantic_conditioners[1]["first_layer"],
        semcross_03.semantic_conditioners[1]["last_layer"],
    ) == (19, 24)
    assert semcross_03.data.nikud_target_prob == 0.2
    assert semcross_03.data.nikud_full_prob == 0.5
    assert semcross_03.data.nikud_word_prob == 0.5
    assert semcross_03.nikud_renikud_dropout == 0.25
    assert semcross_03.run_dir == Path("runs/semcross-03")

    # Invalid configs are rejected.
    with pytest.raises(ValueError, match="requires semantic_conditioner"):
        SemanticSections(semantic_mode="cross_attn")
    with pytest.raises(ValueError, match="only applies when semantic_mode"):
        SemanticSections(semantic_conditioner={}, cross_attn_layers=[2, 5])
    with pytest.raises(ValueError, match="strictly ascending"):
        SemanticSections(
            semantic_mode="cross_attn", semantic_conditioner={}, cross_attn_layers=[5, 2]
        )
    # Last backbone layer (num_layers - 1) is rejected because Option A needs >= 1 layer after it.
    with pytest.raises(ValueError, match="out of range"):
        FlowLMConfig(
            dtype="float32",
            flow={"dim": 16, "depth": 2},
            transformer={
                "d_model": 32,
                "hidden_scale": 2,
                "max_period": 10000,
                "num_heads": 4,
                "num_layers": 6,
            },
            lookup_table={
                "dim": 32,
                "n_bins": 100,
                "tokenizer": "sentencepiece",
                "tokenizer_path": "x",
            },
            semantic_mode="cross_attn",
            cross_attn_layers=[0, 1, 3, 5],
            semantic_conditioner={},
        )

    # load_model_config forwards semantic_mode & cross_attn_layers cleanly.
    merged = load_model_config(
        str(CONFIGS_DIR / "english_2026-04_24l.yaml"),
        {},
        semantic_many=[{"encoder": "dictabert"}, {"encoder": "renikud_plus"}],
        semantic_mode="cross_attn",
    )
    assert merged.flow_lm.semantic_mode == "cross_attn"
    assert merged.flow_lm.cross_attn_layers == [2, 5, 13, 17]
    assert (
        merged.flow_lm.semantic_encoders[0].first_layer,
        merged.flow_lm.semantic_encoders[0].last_layer,
    ) == (16, 21)
    assert (
        merged.flow_lm.semantic_encoders[1].first_layer,
        merged.flow_lm.semantic_encoders[1].last_layer,
    ) == (19, 24)


# ----------------------------------------------------------- step-0 identity & gradients


@pytest.mark.parametrize("configs_fn", [lambda: [small_config()], combined_configs])
def test_step0_exact_identity_and_flamingo_gradient_flow(sp, configs_fn):
    configs = configs_fn()
    plain = make_trainable(sp, None)
    xattn = make_trainable(sp, configs, mode="cross_attn")
    xattn.load_state_dict(plain.state_dict(), strict=False)

    plain.train()
    xattn.train()
    torch.manual_seed(11)
    loss_plain, _ = plain(*make_batch(sp))
    torch.manual_seed(11)
    loss_xattn, metrics = xattn(*make_batch(sp), texts=CORPUS[:3])

    # Bit-exact step-0 loss equivalence with plain model (Flamingo tanh(0) == 0).
    torch.testing.assert_close(loss_plain, loss_xattn, atol=0.0, rtol=0.0)
    assert {"semantic_gate", "semantic_cover"} <= set(metrics)
    assert any(k.startswith("semantic_xattn_gate_l0_") for k in metrics)

    # Step 0 backward: every parameter has a non-None gradient (DDP safe), and every Flamingo
    # gate gets a non-zero gradient immediately because out_proj is non-zero.
    loss_xattn.backward()
    cond = xattn.flow_lm.semantic_fusion
    assert isinstance(cond, SemanticCrossAttentionConditioner)
    assert all(p.grad is not None for p in cond.parameters())
    for block in cond.blocks:
        for tower in block.towers:
            assert tower.gate.grad.abs().item() > 0.0

    # Step 1 after an optimizer step: gates move away from 0, so every block parameter
    # (q_proj, kv_proj, mix_logits, overlap_beta, sink_proj, v_sink, out_proj) gets grad.
    opt = torch.optim.AdamW(
        optimizer_param_groups(xattn, TrainArgs(semantic_lr_scale=3.0)), lr=1e-2
    )
    opt.step()
    opt.zero_grad()
    torch.manual_seed(12)
    loss_step1, _ = xattn(*make_batch(sp), texts=CORPUS[:3])
    loss_step1.backward()
    for block in cond.blocks:
        assert block.q_proj.weight.grad.abs().sum() > 0
        assert block.out_proj.weight.grad.abs().sum() > 0
        for tower in block.towers:
            assert tower.kv_proj.weight.grad.abs().sum() > 0
            assert tower.mix_logits.grad.abs().sum() > 0
            assert tower.sink_proj.weight.grad.abs().sum() > 0
            assert tower.v_sink.grad.abs().sum() > 0


def test_cfg_full_text_dropout_is_ddp_safe(sp):
    model = make_trainable(sp, combined_configs(), mode="cross_attn", text_dropout=1.0)
    model.train()
    loss, _ = model(*make_batch(sp), texts=CORPUS[:3])
    loss.backward()
    assert all(p.grad is not None for p in model.flow_lm.semantic_fusion.parameters())


def test_bfloat16_autocast_forward_and_backward(sp):
    model = make_trainable(sp, combined_configs(), mode="cross_attn")
    model.train()
    with torch.no_grad():
        for block in model.flow_lm.semantic_fusion.blocks:
            for tower in block.towers:
                tower.gate.fill_(0.25)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, _ = model(*make_batch(sp), texts=CORPUS[:3])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.flow_lm.semantic_fusion.parameters()
    )


# ---------------------------------------------- streaming & Option A zero audio overhead


def test_option_a_streaming_zero_audio_step_overhead_and_matches_plain_at_init(sp):
    plain_fl = make_flow_lm(sp, None)
    xattn_fl = make_flow_lm(sp, combined_configs(), mode="cross_attn")
    xattn_fl.load_state_dict(plain_fl.state_dict(), strict=False)

    # Count how many times each cross-attention block forward runs.
    block_calls = [0] * len(xattn_fl.semantic_fusion.blocks)
    for idx, block in enumerate(xattn_fl.semantic_fusion.blocks):
        orig = block.forward

        def wrapped(x, ctx, _orig=orig, _idx=idx):
            block_calls[_idx] += 1
            return _orig(x, ctx)

        block.forward = wrapped

    dummy_cfg = load_config(CONFIGS_DIR / "hebrew_semantic_cross_attn.yaml")

    def run_stream(fl: FlowLMModel, text: str):
        stamp_state_names(fl)
        tts = TTSModel(
            fl,
            temp=0.0,
            sampler_decode_steps=1,
            noise_clamp=None,
            eos_threshold=1e9,
            config=dummy_cfg,
        )
        state = init_states(fl, batch_size=1, sequence_length=40)
        voice = torch.randn(1, 3, DIM)
        tts._run_flow_lm_and_increment_step(model_state=state, audio_conditioning=voice)
        prepared = fl.conditioner.prepare(text)
        tts._run_flow_lm_and_increment_step(
            model_state=state,
            text_tokens=prepared.tokens,
            text=text if fl.semantic_fusion is not None else None,
        )
        latents_q: queue.Queue = queue.Queue()
        tts._autoregressive_generation(
            state, max_frames := 5, frames_after_eos=1, latents_queue=latents_q
        )
        out = []
        while True:
            item = latents_q.get()
            if item is None:
                break
            out.append(item)
        assert len(out) == max_frames
        return torch.cat(out, dim=1)

    torch.manual_seed(99)
    a = run_stream(plain_fl, CORPUS[1])
    torch.manual_seed(99)
    b = run_stream(xattn_fl, CORPUS[1])
    torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    # Option A guarantee: each encoder and each cross-attn block ran EXACTLY ONCE
    # (during the text prompt pass) and ZERO times across all 5 autoregressive audio frames.
    assert [enc.calls for enc in xattn_fl.semantic_fusion.encoders] == [1, 1]
    assert block_calls == [1, 1, 1, 1]


def test_trainable_generate_batched_cfg_matches_plain_at_init_and_diverges_when_open(sp):
    plain = make_trainable(sp, None)
    xattn = make_trainable(sp, combined_configs(), mode="cross_attn")
    xattn.load_state_dict(plain.state_dict(), strict=False)

    texts = CORPUS[:2]
    tokens = [torch.tensor(sp.encode(t)) for t in texts]
    voices = [torch.randn(4, LDIM), torch.randn(2, LDIM)]
    kw = {"max_frames": 4, "temp": 0.0, "n_steps": 1, "cfg_coef": 2.0, "eos_threshold": 1e9}

    torch.manual_seed(5)
    a = plain.generate(tokens, voices, **kw)
    torch.manual_seed(5)
    b = xattn.generate(tokens, voices, texts=texts, **kw)
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)

    # Option A in TrainableTTS.generate: each encoder ran once per row (2 rows), never on
    # CFG null branch and never on subsequent audio frames.
    assert [enc.calls for enc in xattn.flow_lm.semantic_fusion.encoders] == [2, 2]

    # Opening the Flamingo gates changes the generated latents cleanly.
    with torch.no_grad():
        for block in xattn.flow_lm.semantic_fusion.blocks:
            for tower in block.towers:
                tower.gate.fill_(0.5)
    torch.manual_seed(5)
    c = xattn.generate(tokens, voices, texts=texts, **kw)
    assert any(not torch.allclose(x, y) for x, y in zip(a, c, strict=True))


# ------------------------------------------------ checkpoints, exports & optimizer groups


def test_checkpoints_safetensors_and_cross_mode_rejection(sp, tmp_path: Path):
    args = TrainArgs(semantic_lr_scale=3.0)
    xattn = make_trainable(sp, combined_configs(), mode="cross_attn")
    opt = torch.optim.AdamW(optimizer_param_groups(xattn, args), lr=1e-3)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[1]["lr_scale"] == 3.0
    assert {id(p) for p in opt.param_groups[1]["params"]} == set(
        map(id, xattn.flow_lm.semantic_fusion.parameters())
    )

    # No frozen encoder tensors leak into state_dict.
    assert not any("encoder" in k for k in xattn.state_dict())

    # Take one step and save checkpoint + safetensors export.
    loss, _ = xattn(*make_batch(sp), texts=CORPUS[:3])
    loss.backward()
    opt.step()
    ema = EMA(xattn, 0.9)
    ema.update(xattn)
    save_checkpoint(tmp_path, 5, xattn, opt, ema, num_keep=2)
    ckpt = tmp_path / "checkpoint_00000005.pt"

    # Reload into a fresh cross_attn model.
    reloaded = make_trainable(sp, combined_configs(), mode="cross_attn")
    step = load_checkpoint(ckpt, reloaded)
    assert step == 5
    for k, v in xattn.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[k], v)

    # Safetensors metadata carries mode & cross_attn_layers.
    export_path = tmp_path / "model.safetensors"
    safetensors.torch.save_file(
        xattn.flow_lm.state_dict(), export_path, metadata=encoder_metadata(xattn.flow_lm)
    )
    rec = read_encoder_record(export_path)
    assert rec["mode"] == "cross_attn"
    assert rec["cross_attn_layers"] == XATTN_HOOKS
    assert rec == encoder_record(xattn.flow_lm)

    # Loading cross_attn checkpoint into Layer-0 fusion model raises ValueError.
    fusion_model = make_trainable(sp, combined_configs(), mode="fusion")
    with pytest.raises(ValueError, match="semantic mode differs"):
        load_checkpoint(ckpt, fusion_model)

    # Loading cross_attn checkpoint into different hook layers raises ValueError.
    diff_hooks = make_trainable(sp, combined_configs(), mode="cross_attn", hook_layers=[0, 2, 3, 4])
    with pytest.raises(ValueError, match="cross_attn_layers differ"):
        load_checkpoint(ckpt, diff_hooks)

    # Loading Layer-0 fusion record into cross_attn model raises ValueError.
    with pytest.raises(ValueError, match="semantic mode differs"):
        check_encoder_record(encoder_record(xattn.flow_lm), encoder_record(fusion_model.flow_lm))

    # Plain checkpoint warm-starts cross_attn model cleanly (gates stay 0).
    plain_state = make_flow_lm(sp, None).state_dict()
    fresh_xattn = make_flow_lm(sp, combined_configs(), mode="cross_attn")
    load_state_dict_allowing_semantic(fresh_xattn, plain_state, strict=True, recorded_encoder=None)
    for block in fresh_xattn.semantic_fusion.blocks:
        for tower in block.towers:
            assert tower.gate.item() == 0.0

    # Deepcopy shares frozen encoders without duplicating them.
    cloned = copy.deepcopy(xattn.flow_lm)
    for a, b in zip(
        cloned.semantic_fusion.encoders, xattn.flow_lm.semantic_fusion.encoders, strict=True
    ):
        assert a is b
    assert (
        cloned.semantic_fusion.blocks[0].q_proj.weight
        is not xattn.flow_lm.semantic_fusion.blocks[0].q_proj.weight
    )


def test_has_diacritics_detection():
    from pocket_tts.conditioners.semantic_cross_attn import has_diacritics

    assert has_diacritics("שָׁלוֹם עולם")
    assert has_diacritics("כל העולם כֻּלּוֹ")  # single diacritized word
    assert has_diacritics("\ufb2aלום")  # Hebrew presentation form (shin with shin dot)
    assert not has_diacritics("כל העולם כולו גשר צר מאוד.")
    assert not has_diacritics("ב-14:30 hello ־ ׃")  # maqaf / sof pasuq are punctuation, not marks
    assert not has_diacritics("")


def test_nikud_renikud_dropout_only_drops_renikud_on_diacritized_training_rows(sp):
    """When a training sentence carries diacritics, `nikud_renikud_dropout` drops the
    `renikud_plus` tower input with that probability (leaving DictaBERT intact, never dropping
    plain sentences, never dropping in eval mode, and keeping every parameter in autograd)."""
    plain_text = "שלום עולם"
    nikud_text = "שָׁלוֹם עולם"

    # 1. Full drop (p=1.0) on a batch of ONLY diacritized rows exercises the nmax==0 path and
    #    verifies DDP safety (every parameter gets a finite gradient), zero Renikud calls, and
    #    intact DictaBERT calls.
    model = make_trainable(sp, combined_configs(), mode="cross_attn", text_dropout=0.0)
    model.args.nikud_renikud_dropout = 1.0
    model.train()
    enc_dicta, enc_renikud = model.flow_lm.semantic_fusion.encoders
    enc_dicta.calls = enc_renikud.calls = 0

    toks = [
        torch.tensor(sp.encode(nikud_text), dtype=torch.long),
        torch.tensor(sp.encode(nikud_text), dtype=torch.long),
    ]
    lat = torch.randn(2, 6, LDIM)
    mask = torch.ones(2, 6, dtype=torch.bool)
    voice = torch.randn(2, 3, LDIM)

    loss, metrics = model(lat, mask, toks, voice, texts=[nikud_text, nikud_text])
    assert torch.isfinite(loss)
    loss.backward()
    assert enc_dicta.calls == 2
    assert enc_renikud.calls == 0
    assert metrics["semantic_nikud_row_frac"].item() == pytest.approx(1.0)
    assert metrics["semantic_drop_renikud_plus"].item() == pytest.approx(1.0)
    assert metrics["semantic_cover_renikud_plus"].item() == pytest.approx(0.0)
    assert metrics["semantic_cover_dictabert"].item() > 0.0
    assert all(p.grad is not None for p in model.flow_lm.semantic_fusion.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.flow_lm.semantic_fusion.parameters())

    # 2. Mixed batch (1 plain + 1 diacritized) at p=1.0: ONLY the diacritized row drops Renikud.
    model.zero_grad()
    enc_dicta.calls = enc_renikud.calls = 0
    mixed_toks = [
        torch.tensor(sp.encode(plain_text), dtype=torch.long),
        torch.tensor(sp.encode(nikud_text), dtype=torch.long),
    ]
    _, metrics = model(lat, mask, mixed_toks, voice, texts=[plain_text, nikud_text])
    assert enc_dicta.calls == 2
    assert enc_renikud.calls == 1  # ran on plain_text only
    assert metrics["semantic_nikud_row_frac"].item() == pytest.approx(0.5)
    assert metrics["semantic_drop_renikud_plus"].item() == pytest.approx(0.5)

    # 3. Eval mode never drops Renikud even on diacritized rows at p=1.0.
    model.eval()
    enc_dicta.calls = enc_renikud.calls = 0
    with torch.no_grad():
        model(lat, mask, toks, voice, texts=[nikud_text, nikud_text])
    assert enc_dicta.calls == 2
    assert enc_renikud.calls == 2

    # 4. Empirical rate check at p=0.25 across 400 diacritized rows + 400 plain rows.
    model.train()
    model.args.nikud_renikud_dropout = 0.25
    torch.manual_seed(0)
    enc_renikud.calls = 0
    for _ in range(200):
        with torch.no_grad():
            model(lat, mask, toks, voice, texts=[nikud_text, nikud_text])
    drop_rate_nikud = 1.0 - enc_renikud.calls / 400
    assert drop_rate_nikud == pytest.approx(0.25, abs=0.05)

    enc_renikud.calls = 0
    plain_toks = [
        torch.tensor(sp.encode(plain_text), dtype=torch.long),
        torch.tensor(sp.encode(plain_text), dtype=torch.long),
    ]
    for _ in range(50):
        with torch.no_grad():
            model(lat, mask, plain_toks, voice, texts=[plain_text, plain_text])
    assert enc_renikud.calls == 100  # 0% dropped on plain sentences
