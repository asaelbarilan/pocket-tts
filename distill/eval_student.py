"""Report the student's fev on both splits, which separates "too little data" from "too small".

A plateau is ambiguous on its own. If train fev and valid fev plateau together the student is
underfitting -- capacity or optimisation -- and more sentences will not help. If train fev runs
well ahead of valid fev it has memorised the corpus and more sentences will.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from distill.student import CharStudent
from distill.train_student import TeacherDump, collate, fev


def score(model, loader, dev) -> tuple[float, list[float]]:
    model.eval()
    se = sd = None
    with torch.no_grad():
        for ids, pad, teacher in loader:
            ids, pad = ids.to(dev), pad.to(dev)
            pred = model(ids, pad)
            a, b = fev(pred, teacher.to(dev).float(), ~pad)
            se = a if se is None else se + a
            sd = b if sd is None else sd + b
    return float(1 - se.sum() / sd.sum()), (1 - se / sd).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    dump = Path(args.dump)
    ck = torch.load(args.checkpoint or dump / "student.pt", map_location="cpu", weights_only=False)
    a, meta = ck["args"], ck["meta"]
    rows = [json.loads(l) for l in (dump / "index.jsonl").open(encoding="utf-8")]
    n_valid = max(1, int(len(rows) * a["valid_frac"]))
    splits = {"train": rows[:-n_valid], "valid": rows[-n_valid:]}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharStudent(vocab_size=ck["vocab_size"], n_taps=len(meta["layers"]),
                        teacher_hidden=meta["hidden"], d_model=a["d_model"],
                        n_layers=a["layers"], tap_rank=a["tap_rank"] or None,
                        tap_depth=a.get("tap_depth", False)).to(dev)
    model.load_state_dict(ck["model"])

    print(f"student {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  "
          f"d_model {a['d_model']}  layers {a['layers']}  vocab {ck['vocab_size']}")
    per = {}
    for name, rs in splits.items():
        loader = DataLoader(TeacherDump(dump, rs), batch_size=args.batch, collate_fn=collate)
        overall, layers = score(model, loader, dev)
        per[name] = layers
        print(f"{name:6s} n={len(rs):5d}  fev {overall:+.3f}")
    print("\nlayer   train   valid")
    for k, layer in enumerate(meta["layers"]):
        print(f"  {layer:2d}   {per['train'][k]:+.3f}  {per['valid'][k]:+.3f}")


if __name__ == "__main__":
    main()
