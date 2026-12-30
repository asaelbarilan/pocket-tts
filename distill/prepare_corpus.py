"""Turn the Phonikud corpus into the jsonl `dump_teacher.py` reads.

Why this corpus and not our manifests: the teacher was trained on 1.52M sentences aligned
character-to-IPA out of ~1.7K hours of Vox Knesset audio (ReNikud, arXiv 2606.20179). Our
12,010 TTS transcripts are 0.8% of that, which is too small to tell a student that has run out
of capacity from one that has run out of Hebrew. This corpus is the teacher's own domain,
public and CC-licensed.

Input: a two-column TSV, unvocalized Hebrew <TAB> IPA, no header, e.g.

    אדוני ראש	ʔadˈonj ʁˈoʃ

The IPA column is carried through unchanged. The hint loss never looks at it, but stage 3 --
the consonant/vowel/stress heads -- is trained from it, and that is the point of taking the
labels from here rather than from a second teacher pass.

    python distill/prepare_corpus.py voxknesset-whisper-abjad-he-ipa.tsv \
        artifacts/distill/corpus.jsonl --limit 200000 --min-chars 12
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

NIQQUD = {c for c in map(chr, range(0x0591, 0x05C8))}


def clean(text: str) -> str:
    """Strip marks the encoders drop anyway, so a line is not counted twice over a mark."""
    text = unicodedata.normalize("NFC", text).strip()
    return "".join(c for c in text if c not in NIQQUD)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="rows to keep; 0 for all")
    ap.add_argument("--min-chars", type=int, default=12,
                    help="the corpus is fragmented, and two-word fragments teach little context")
    ap.add_argument("--max-chars", type=int, default=400)
    args = ap.parse_args()

    seen: set[str] = set()
    kept = dropped_short = dropped_dup = dropped_bad = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.tsv.open(encoding="utf-8") as src, args.out.open("w", encoding="utf-8") as dst:
        for line in src:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                dropped_bad += 1
                continue
            text, ipa = clean(parts[0]), parts[1].strip()
            if not text or not ipa:
                dropped_bad += 1
                continue
            if not (args.min_chars <= len(text) <= args.max_chars):
                dropped_short += 1
                continue
            if text in seen:
                dropped_dup += 1
                continue
            seen.add(text)
            # "transcript" is the key dump_teacher.py reads; "ipa" rides along for stage 3.
            dst.write(json.dumps({"transcript": text, "ipa": ipa}, ensure_ascii=False) + "\n")
            kept += 1
            if args.limit and kept >= args.limit:
                break

    chars = sum(len(t) for t in seen)
    print(f"kept {kept:,} rows, {chars:,} characters "
          f"(mean {chars / max(kept, 1):.0f})")
    print(f"dropped: {dropped_short:,} out of length, {dropped_dup:,} duplicate, "
          f"{dropped_bad:,} malformed")
    print(f"teacher dump would be {chars * 13 * 1024 * 2 / 1e9:.1f} GB "
          f"and take {chars / 599 / 60:.0f} min at 599 chars/s")


if __name__ == "__main__":
    main()
