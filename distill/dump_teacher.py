"""Dump RenikudPlus's layer 8-20 states for a set of transcripts, once, to a memmap.

Why a dump and not an online teacher: the ONNX encoder runs at 214 characters a second on
this CPU (8 threads, measured 2026-12-26), i.e. 541 ms for a median 112-character sentence
and 108 minutes for one pass over the 12,010 local transcripts. That is too slow to sit
inside a dataloader for many epochs, so the teacher runs once and the student reads bytes.

Why the dump is capped: 13 layers x 1024 channels at fp16 is 27 kB per *character*, so the
full 1.35M-character corpus would be 36 GB. The default limit keeps the smoke run at a few
GB; scaling past it needs a cheaper target than 13 dense layers, not a bigger disk.

Writes, into --out:
  states.f16   [total_chars, 13, 1024] float16, sentences concatenated in index order
  index.jsonl  one row per sentence: text, ids, offset, n_chars
  meta.json    shapes, the encoder identity, and the measured run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from distill.teacher import LAYERS, REVISION, build

DEFAULTS = [
    "data/hebrew_pilot_v5/train_aligned.jsonl",
    "data/hebrew_pilot_v5/valid_aligned.jsonl",
    "data/hebrew_official_pilot/train_aligned.jsonl",
    "data/hebrew_official_pilot/valid_aligned.jsonl",
]


def transcripts(paths: list[str], limit: int | None) -> list[str]:
    """Unique transcripts in first-seen order, so a bigger --limit is a superset."""
    seen: dict[str, None] = {}
    for p in paths:
        f = Path(p)
        if not f.is_file():
            raise FileNotFoundError(p)
        for line in f.open(encoding="utf-8"):
            t = json.loads(line).get("transcript", "").strip()
            if t:
                seen.setdefault(t, None)
            if limit and len(seen) >= limit:
                return list(seen)
    return list(seen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--manifests", nargs="*", default=DEFAULTS)
    ap.add_argument("--limit", type=int, default=1000, help="sentences; 0 for all")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    texts = transcripts(args.manifests, args.limit or None)
    enc = build("cpu", threads=args.threads)
    dev = torch.device("cpu")

    # One tokenize pass first, so the memmap is allocated exactly and never grown.
    tokenized = [enc.tokenize(t)[0] for t in texts]
    total = sum(len(i) for i in tokenized)
    hidden = enc.hidden_size
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(texts)} sentences, {total} characters -> "
          f"{total * len(LAYERS) * hidden * 2 / 1e9:.2f} GB", flush=True)

    states = np.lib.format.open_memmap(
        out / "states.f16", mode="w+", dtype=np.float16, shape=(total, len(LAYERS), hidden)
    )
    t0, offset = time.perf_counter(), 0
    with (out / "index.jsonl").open("w", encoding="utf-8") as ix:
        for k, (text, ids) in enumerate(zip(texts, tokenized)):
            got = enc.encode(ids, LAYERS, dev)  # [13, n, hidden]
            n = got.shape[1]
            assert n == len(ids), f"{n} states for {len(ids)} ids"
            states[offset : offset + n] = got.permute(1, 0, 2).to(torch.float16).numpy()
            ix.write(json.dumps(
                {"text": text, "ids": ids, "offset": offset, "n": n}, ensure_ascii=False) + "\n")
            offset += n
            if (k + 1) % 50 == 0:
                done = time.perf_counter() - t0
                print(f"  {k + 1}/{len(texts)}  {done / 60:.1f} min  "
                      f"eta {(len(texts) - k - 1) * done / (k + 1) / 60:.1f} min", flush=True)
    states.flush()
    elapsed = time.perf_counter() - t0
    (out / "meta.json").write_text(json.dumps({
        "model_name": "notmax123/RenikudPlus",
        "revision": REVISION,
        "layers": LAYERS,
        "hidden": hidden,
        # The FULL vocabulary, not the ids this corpus happens to use: a student sized to the
        # ids seen in a 1,000-sentence dump cannot embed a character it meets later.
        "vocab_size": len(enc.tokenizer.vocab),
        "sentences": len(texts),
        "characters": total,
        "dtype": "float16",
        "manifests": args.manifests,
        "seconds": round(elapsed, 1),
        "chars_per_second": round(total / elapsed, 1),
    }, indent=2), encoding="utf-8")
    print(f"done in {elapsed / 60:.1f} min, {total / elapsed:.0f} chars/s -> {out}")


if __name__ == "__main__":
    main()
