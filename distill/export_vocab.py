"""Export RenikudPlus's character vocabulary, so the student needs no ONNX at inference.

The student is trained on token ids produced by `RenikudTokenizer`, whose vocabulary lives in
the ONNX file's metadata. Shipping the student without the vocabulary would ship a model whose
inputs cannot be produced -- the external dependency back by the side door. This writes it to
JSON, where the same tokenizer can be rebuilt from it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from distill.teacher import REVISION


def main(out: str) -> None:
    import onnx
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("notmax123/RenikudPlus", "model.onnx", revision=REVISION)
    # Metadata only: load_external_data=False keeps the 1.2 GB of weights off the heap.
    model = onnx.load(path, load_external_data=False)
    meta = {p.key: p.value for p in model.metadata_props}
    vocab = {str(k): int(v) for k, v in json.loads(meta["vocab"]).items()}
    payload = {
        "model_name": "notmax123/RenikudPlus",
        "revision": REVISION,
        "cls_token_id": int(meta["cls_token_id"]),
        "sep_token_id": int(meta["sep_token_id"]),
        "vocab_size": max(vocab.values()) + 1,
        "vocab": vocab,
    }
    Path(out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(vocab)} entries, ids 0..{payload['vocab_size'] - 1} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "artifacts/distill/renikud_vocab.json")
