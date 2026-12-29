"""The teacher: RenikudPlus's encoder layers 8-20, exactly as the conditioner runs them.

One place that builds the frozen teacher, so the dump and any later check cannot drift from
what production uses. DictaBERT is deliberately absent: the 2026-11-13 ablation measured it at
1/18 on the gender anchors against a chance of 9, and fusing it pulled 12/18 down to 2/18.
"""

from __future__ import annotations

import time

from pocket_tts.conditioners.semantic_renikud import RenikudPlusEncoder
from pocket_tts.utils.config import SemanticConditionerConfig

# Pinned in training/configs/fem_oversample.yaml; the same sha the deploy store holds.
REVISION = "679c56ca449d41873fb8ff7711ddf7563d28198f"
FIRST_LAYER, LAST_LAYER = 8, 20
LAYERS = list(range(FIRST_LAYER, LAST_LAYER + 1))


def build(provider: str = "cuda", threads: int = 4) -> RenikudPlusEncoder:
    config = SemanticConditionerConfig(
        encoder="renikud_plus",
        model_name="notmax123/RenikudPlus",
        revision=REVISION,
        filename="model.onnx",
        hidden_size=1024,
        first_layer=FIRST_LAYER,
        last_layer=LAST_LAYER,
        max_tokens=2048,
        onnx_threads=threads,
        onnx_provider=provider,
    )
    return RenikudPlusEncoder.from_config(config)


if __name__ == "__main__":
    import sys

    import torch

    provider = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    t0 = time.perf_counter()
    enc = build(provider)
    print(f"loaded in {time.perf_counter() - t0:.1f}s  hidden={enc.hidden_size} tapped={enc.tapped}")

    text = "מי אוספת את ילדיך, את פנויה?"
    ids, spans = enc.tokenize(text)
    print(f"text={text!r}  chars={len(text)}  ids={len(ids)}  spans={len(spans)}")

    dev = torch.device("cpu")
    states = enc.encode(ids, LAYERS, dev)  # warm up
    times = []
    for _ in range(5):
        t = time.perf_counter()
        enc.encode(ids, LAYERS, dev)
        times.append(time.perf_counter() - t)
    print(f"states {tuple(states.shape)} {states.dtype}")
    print(f"encode {1000 * min(times):.0f}-{1000 * max(times):.0f} ms over 5 runs")
    print(f"bytes per sentence at fp16: {states.numel() * 2 / 1e6:.2f} MB")
