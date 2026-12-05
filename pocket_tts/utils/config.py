"""Configuration models for loading YAML config files."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from pocket_tts.utils.utils import download_if_necessary

CONFIGS_DIR = Path(__file__).parent.parent / "config"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Flow configuration
class FlowConfig(StrictModel):
    dim: int
    depth: int
    # "lsd" (2 time conditions, 1-step decode) or "flow_matching" (1 time
    # condition, Euler integration; needs >= 16 decode steps).
    type: str = "lsd"


# Transformer configuration for FlowLM
class FlowLMTransformerConfig(StrictModel):
    hidden_scale: int
    max_period: int
    d_model: int
    num_heads: int
    num_layers: int


class LookupTable(StrictModel):
    dim: int
    n_bins: int
    tokenizer: str
    tokenizer_path: str


DICTABERT_LARGE = "dicta-il/dictabert-large"
DICTABERT_LARGE_REVISION = "a972ffb612c03bcfb128f10f5ef4462f7adb9844"
RENIKUD_PLUS = "notmax123/RenikudPlus"
RENIKUD_PLUS_REVISION = "679c56ca449d41873fb8ff7711ddf7563d28198f"
# fp32 on purpose: the int8 file (model_int8.onnx) is about 5% off, and training and inference
# must read the same encoder.
RENIKUD_PLUS_FILENAME = "model.onnx"

SemanticEncoderName = Literal["dictabert", "renikud_plus"]
SemanticMode = Literal["fusion", "cross_attn"]

# Default encoder layer bands in `semantic_mode: cross_attn` when an entry omits
# `first_layer` / `last_layer`: DictaBERT taps upper-middle semantic layers (skipping MLM
# surface layers 22-24), while RenikudPlus taps its top speaker-free G2P layers (19-24;
# speaker FiLM sits above layer 24).
_CROSS_ATTN_LAYER_DEFAULTS: dict[str, tuple[int, int]] = {
    "dictabert": (16, 21),
    "renikud_plus": (19, 24),
}


def default_cross_attn_layers(num_layers: int) -> list[int]:
    """Default 0-based backbone layer indices after which semantic cross-attention runs:
    two lower layers and two mid-high layers ([2, 5, 13, 17] on a 24-layer backbone).

    Under Option A (text-prefix cross-attention), at least one self-attention layer must follow
    the last hook so audio tokens can attend to the updated text representations, so indices
    always satisfy `0 <= idx <= num_layers - 2`."""
    if num_layers < 2:
        raise ValueError(
            f"semantic_mode: cross_attn requires transformer.num_layers >= 2, got {num_layers}"
        )
    if num_layers == 24:
        return [2, 5, 13, 17]
    max_idx = num_layers - 2
    if num_layers <= 5:
        return list(range(max_idx + 1))
    anchors = (2 / 23, 5 / 23, 13 / 23, 17 / 23)
    picks: list[int] = []
    for ratio in anchors:
        idx = min(max_idx, round(ratio * (num_layers - 1)))
        while idx in picks and idx < max_idx:
            idx += 1
        if idx not in picks:
            picks.append(idx)
    return sorted(picks)


# What an omitted key means, per encoder. `max_tokens` includes [CLS] and [SEP].
_ENCODER_DEFAULTS: dict[str, dict[str, object]] = {
    "dictabert": {
        "model_name": DICTABERT_LARGE,
        "revision": DICTABERT_LARGE_REVISION,
        "max_tokens": 512,
    },
    "renikud_plus": {
        "model_name": RENIKUD_PLUS,
        "revision": RENIKUD_PLUS_REVISION,
        "filename": RENIKUD_PLUS_FILENAME,
        "max_tokens": 2048,
        "onnx_threads": 1,
        "onnx_provider": "cuda",
    },
}
# Keys that only mean something for one encoder.
_RENIKUD_ONLY = ("filename", "onnx_threads", "onnx_provider")


class SemanticConditionerConfig(StrictModel):
    """Optional frozen-encoder features fused into the text prefix
    (pocket_tts/conditioners/semantic.py).

    Every field has a default, so `semantic_conditioner: {}` turns the feature on as designed,
    with DictaBERT. `encoder` selects the encoder; an omitted `encoder` means `dictabert`, so
    configs written before the choice existed read exactly as before. Fields that are omitted
    take the selected encoder's defaults (`_ENCODER_DEFAULTS`).
    """

    encoder: SemanticEncoderName = "dictabert"
    model_name: str = DICTABERT_LARGE
    revision: str = DICTABERT_LARGE_REVISION
    # renikud_plus only: the ONNX file inside the Hugging Face repo.
    filename: str | None = None
    # Width of the encoder's hidden states; checked against the encoder when it loads.
    hidden_size: int = 1024
    # Encoder layers mixed by learned softmax weights, 1-based and inclusive (0 would be the
    # embedding output, which is never used).
    first_layer: int = 8
    last_layer: int = 20
    # "scalar": one gate value per token. "vector": one per model channel.
    gate: Literal["scalar", "vector"] = "scalar"
    gate_hidden: int = 256
    # The encoder's position limit, [CLS] and [SEP] included. Longer texts are encoded in
    # independent windows of max_tokens - 2 tokens.
    max_tokens: int = 512
    # renikud_plus only: ONNX Runtime intra-op threads (1 matches `torch.set_num_threads(1)`).
    onnx_threads: int | None = None
    # RenikudPlus only. Defaults to CUDA; set cpu explicitly on non-CUDA hosts.
    # Runtime placement is not encoder identity: both paths use the same frozen fp32 weights.
    onnx_provider: Literal["cpu", "cuda"] | None = None

    @model_validator(mode="before")
    @classmethod
    def _encoder_defaults(cls, data):
        if not isinstance(data, dict):
            return data
        defaults = _ENCODER_DEFAULTS.get(data.get("encoder") or "dictabert")
        if defaults is None:  # an unknown name: the Literal reports it
            return data
        return {**defaults, **{k: v for k, v in data.items() if v is not None}}

    @model_validator(mode="after")
    def _check_band(self) -> "SemanticConditionerConfig":
        if not 1 <= self.first_layer <= self.last_layer:
            raise ValueError(
                f"semantic_conditioner layers must satisfy 1 <= first_layer <= last_layer, "
                f"got {self.first_layer}..{self.last_layer}"
            )
        if self.max_tokens < 3:
            raise ValueError("semantic_conditioner.max_tokens must leave room for [CLS] and [SEP]")
        if self.encoder != "renikud_plus":
            stray = [k for k in _RENIKUD_ONLY if getattr(self, k) is not None]
            if stray:
                raise ValueError(
                    f"semantic_conditioner.{stray[0]} only applies to encoder: renikud_plus"
                )
        elif self.onnx_threads is not None and self.onnx_threads < 1:
            raise ValueError("semantic_conditioner.onnx_threads must be >= 1")
        return self

    def identity(self) -> dict[str, str]:
        """What a trained fusion is tied to: the encoder and its exact weights (name,
        revision, and for ONNX the file) plus the layer band the mix weights index. Recorded
        next to the fusion tensors in checkpoints and exports."""
        out = {"encoder": self.encoder, "model_name": self.model_name, "revision": self.revision}
        if self.filename is not None:
            out["filename"] = self.filename
        out["layers"] = f"{self.first_layer}-{self.last_layer}"
        return out


# The most encoders one fusion combines.
MAX_SEMANTIC_ENCODERS = 2


class SemanticSections(StrictModel):
    """The two ways a config names its semantic encoders, and what they mean together.

    - `semantic_conditioner`: one encoder (the legacy, singular form).
    - `semantic_conditioners`: a list of encoders. Two entries select the combined fusion, in
      which one learned gate per encoder weighs each encoder's contribution (CombinedSemanticFusion).
      A list of one is the singular form: it is normalized to `semantic_conditioner`, so its
      tensors and checkpoints are the single-encoder ones.

    Setting both is an error. Each list entry is a full SemanticConditionerConfig (its own
    encoder, model, revision, layer band, limits). `gate` and `gate_hidden` belong to the
    fusion, not to an encoder, so every entry must agree on them (they default alike).
    """

    # Off unless one of the two is present.
    semantic_conditioner: SemanticConditionerConfig | None = None
    semantic_conditioners: list[SemanticConditionerConfig] | None = None
    # "fusion" (default): Layer-0 residual fusion on the text prefix.
    # "cross_attn": untouched LUT at Layer 0 + split-head gated cross-attention blocks
    #               inside the backbone (pocket_tts/conditioners/semantic_cross_attn.py).
    semantic_mode: SemanticMode = "fusion"
    # Only for semantic_mode: "cross_attn": 0-based backbone layer indices after which
    # cross-attention runs. None resolves to default_cross_attn_layers(num_layers)
    # ([2, 5, 13, 17] for 24-layer FlowLM).
    cross_attn_layers: list[int] | None = None

    @model_validator(mode="before")
    @classmethod
    def _cross_attn_encoder_band_defaults(cls, data):
        if not isinstance(data, dict) or data.get("semantic_mode") != "cross_attn":
            return data

        def _with_band(entry):
            if not isinstance(entry, dict):
                return entry
            if "first_layer" in entry or "last_layer" in entry:
                return entry
            enc = entry.get("encoder") or "dictabert"
            band = _CROSS_ATTN_LAYER_DEFAULTS.get(enc)
            if band is None:
                return entry
            return {**entry, "first_layer": band[0], "last_layer": band[1]}

        out = dict(data)
        if isinstance(out.get("semantic_conditioner"), dict):
            out["semantic_conditioner"] = _with_band(out["semantic_conditioner"])
        if isinstance(out.get("semantic_conditioners"), list):
            out["semantic_conditioners"] = [_with_band(e) for e in out["semantic_conditioners"]]
        return out

    @model_validator(mode="after")
    def _check_semantic_sections(self) -> "SemanticSections":
        many = self.semantic_conditioners
        if many is not None:
            if self.semantic_conditioner is not None:
                raise ValueError(
                    "set either semantic_conditioner (one encoder) or semantic_conditioners "
                    "(a list of encoders), not both"
                )
            if not 1 <= len(many) <= MAX_SEMANTIC_ENCODERS:
                raise ValueError(
                    f"semantic_conditioners takes 1 to {MAX_SEMANTIC_ENCODERS} encoders, "
                    f"got {len(many)}"
                )
            if len(many) == 1:
                self.semantic_conditioner, self.semantic_conditioners = many[0], None
            else:
                for key in ("gate", "gate_hidden"):
                    values = {getattr(c, key) for c in many}
                    if len(values) > 1:
                        raise ValueError(
                            f"semantic_conditioners: `{key}` belongs to the whole fusion, so every "
                            f"entry must agree on it (got {sorted(map(str, values))})"
                        )
                weights = [(c.encoder, c.model_name, c.revision, c.filename) for c in many]
                if len(set(weights)) < len(weights):
                    raise ValueError(
                        "semantic_conditioners names the same encoder twice "
                        f"({many[0].model_name}@{many[0].revision}); give two different encoders"
                    )
        if self.semantic_mode == "cross_attn":
            if not self.semantic_encoders:
                raise ValueError(
                    "semantic_mode: cross_attn requires semantic_conditioner or "
                    "semantic_conditioners"
                )
        elif self.cross_attn_layers is not None:
            raise ValueError("cross_attn_layers only applies when semantic_mode is 'cross_attn'")
        if self.cross_attn_layers is not None:
            if not self.cross_attn_layers:
                raise ValueError("cross_attn_layers must not be empty")
            if any(idx < 0 for idx in self.cross_attn_layers):
                raise ValueError(
                    f"cross_attn_layers indices must be >= 0, got {self.cross_attn_layers}"
                )
            if len(set(self.cross_attn_layers)) != len(self.cross_attn_layers):
                raise ValueError(
                    f"cross_attn_layers must not contain duplicates, got {self.cross_attn_layers}"
                )
            if self.cross_attn_layers != sorted(self.cross_attn_layers):
                raise ValueError(
                    "cross_attn_layers must be in strictly ascending order, "
                    f"got {self.cross_attn_layers}"
                )
        return self

    @property
    def semantic_encoders(self) -> list[SemanticConditionerConfig]:
        """The configured encoders in order: none, one (legacy form) or the combined list."""
        if self.semantic_conditioners is not None:
            return list(self.semantic_conditioners)
        return [] if self.semantic_conditioner is None else [self.semantic_conditioner]


# Root configuration
class FlowLMConfig(SemanticSections):
    """Root configuration model for YAML config files."""

    dtype: str

    # Nested configurations
    flow: FlowConfig
    transformer: FlowLMTransformerConfig

    # conditioning
    lookup_table: LookupTable
    weights_path: str | None = None
    insert_bos_before_voice: bool = False

    @model_validator(mode="after")
    def _check_cross_attn(self) -> "FlowLMConfig":
        if self.semantic_mode != "cross_attn":
            return self
        num_layers = self.transformer.num_layers
        if num_layers < 2:
            raise ValueError(
                f"semantic_mode: cross_attn requires transformer.num_layers >= 2, got {num_layers}"
            )
        if self.cross_attn_layers is None:
            self.cross_attn_layers = default_cross_attn_layers(num_layers)
        else:
            oob = [idx for idx in self.cross_attn_layers if idx >= num_layers - 1]
            if oob:
                raise ValueError(
                    f"cross_attn_layers {oob} out of range for transformer with "
                    f"{num_layers} layers (valid: 0..{num_layers - 2}; at least one "
                    "self-attention layer must follow the last text cross-attention hook)"
                )
        num_encoders = len(self.semantic_encoders)
        if self.transformer.num_heads % num_encoders != 0:
            raise ValueError(
                f"semantic_mode: cross_attn splits transformer.num_heads "
                f"({self.transformer.num_heads}) evenly across {num_encoders} encoders"
            )
        head_dim = self.transformer.d_model // self.transformer.num_heads
        if self.transformer.d_model % self.transformer.num_heads != 0 or head_dim % 4 != 0:
            raise ValueError(
                f"semantic_mode: cross_attn requires head_dim = d_model / num_heads divisible "
                f"by 4 for 2D interval RoPE (got d_model={self.transformer.d_model}, "
                f"num_heads={self.transformer.num_heads})"
            )
        return self


# SEANet configuration
class SEANetConfig(StrictModel):
    dimension: int
    channels: int
    n_filters: int
    n_residual_layers: int
    ratios: list[int]
    kernel_size: int
    residual_kernel_size: int
    last_kernel_size: int
    dilation_base: int
    pad_mode: str
    compress: int


# Transformer configuration for Mimi
class MimiTransformerConfig(StrictModel):
    d_model: int
    input_dimension: int
    output_dimensions: tuple[int, ...]
    num_heads: int
    num_layers: int
    layer_scale: float
    context: int
    max_period: float = 10000.0
    dim_feedforward: int


# Quantizer configuration
class QuantizerConfig(StrictModel):
    dimension: int
    output_dimension: int


# Root configuration
class MimiConfig(StrictModel):
    """Root configuration model for Mimi YAML config files."""

    dtype: str

    # Sample rate and channels
    sample_rate: int
    channels: int
    frame_rate: float

    # SEANet configurations
    seanet: SEANetConfig

    # Transformer
    transformer: MimiTransformerConfig

    # Quantizer
    quantizer: QuantizerConfig
    weights_path: str | None = None
    inner_dim: int | None = None
    outer_dim: int | None = None


class Config(StrictModel):
    flow_lm: FlowLMConfig
    mimi: MimiConfig
    weights_path: str | None = None
    weights_path_without_voice_cloning: str | None = None
    pad_with_spaces_for_short_inputs: bool = False
    remove_semicolons: bool = False
    # Map curly quotes, Unicode dashes and invisible marks to the plain forms the training text
    # was normalized to (pocket_tts/utils/text_fold.py). On for models trained on such text.
    fold_text: bool = False
    model_recommended_frames_after_eos: int | None = None
    default_temperature: float = 0.7


def load_config(yaml_path: str | Path) -> Config:
    yaml_path = download_if_necessary(str(yaml_path))

    if not yaml_path.exists():
        if yaml_path.is_relative_to(CONFIGS_DIR):
            raise FileNotFoundError(
                f"Config file not found: {yaml_path}. "
                f"Did you make a typo? Available languages: {[p.stem for p in CONFIGS_DIR.glob('*.yaml')]}"
            )
        raise FileNotFoundError(f"Config file not found: {yaml_path}. Did you make a typo?")

    with open(yaml_path, "r") as f:
        config_dict = yaml.safe_load(f)

    return Config(**config_dict)
