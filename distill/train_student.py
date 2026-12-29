"""Train the char student to reproduce RenikudPlus's layer 8-20 states (FitNets hint loss).

The number to read is not the loss but **fev**, the fraction of the teacher's variance the
student explains: 1 - MSE / Var(teacher), per layer and overall. MSE alone is unreadable --
predicting the per-channel mean already scores some MSE, and the layers differ in scale by
more than an order of magnitude. fev = 0 is "no better than the mean", fev = 1 is exact.

This is step one of two. The hint loss alone is not the plan; the per-character vowel and
stress labels from RenikudPlus's unpruned heads are the second, dense objective
(`docs/distillation-architectures.md`, option 3). Hints first, because they need no new
teacher pass and they prove the pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from distill.student import CharStudent


class TeacherDump(Dataset):
    def __init__(self, out: Path, rows: list[dict]):
        self.states = np.load(out / "states.f16", mmap_mode="r")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int):
        r = self.rows[k]
        got = np.asarray(self.states[r["offset"] : r["offset"] + r["n"]])  # [n, 13, hidden]
        return torch.tensor(r["ids"], dtype=torch.long), torch.from_numpy(got.copy())


def collate(batch):
    lens = [len(ids) for ids, _ in batch]
    t_max = max(lens)
    n_taps, hidden = batch[0][1].shape[1], batch[0][1].shape[2]
    ids = torch.zeros(len(batch), t_max, dtype=torch.long)
    pad = torch.ones(len(batch), t_max, dtype=torch.bool)
    teacher = torch.zeros(len(batch), n_taps, t_max, hidden, dtype=torch.float16)
    for k, (i, s) in enumerate(batch):
        n = len(i)
        ids[k, :n] = i
        pad[k, :n] = False
        teacher[k, :, :n] = s.permute(1, 0, 2)
    return ids, pad, teacher


def fev(pred: Tensor, target: Tensor, keep: Tensor) -> tuple[Tensor, Tensor]:
    """Per-layer (sum of squared error, sum of squared deviation from the baseline).

    The baseline is each *channel's* own mean, not one mean per layer: predicting a channel's
    mean is the trivial thing a student could do, and scoring against the weaker per-layer
    mean would inflate fev. keep [B, T] is True on real characters.
    """
    m = keep[:, None, :, None]
    chars = m.sum().clamp(min=1)
    se = (((pred - target) ** 2) * m).sum(dim=(0, 2, 3))
    mean = (target * m).sum(dim=(0, 2), keepdim=True) / chars  # [1, taps, 1, hidden]
    sd = (((target - mean) ** 2) * m).sum(dim=(0, 2, 3))
    return se, sd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", default=None, help="where to write student.pt (default: --dump)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--tap-rank", type=int, default=0, help="0 for full-rank taps")
    ap.add_argument("--tap-depth", action="store_true",
                    help="read each tap from its own student layer instead of all from the top")
    ap.add_argument("--vocab-size", type=int, default=0,
                    help="0: take it from the dump's meta.json")
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dump = Path(args.dump)
    meta = json.loads((dump / "meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (dump / "index.jsonl").open(encoding="utf-8")]
    seen = max(max(r["ids"]) for r in rows) + 1
    vocab = args.vocab_size or meta.get("vocab_size") or seen
    if vocab < seen:
        raise SystemExit(f"vocab_size {vocab} is below the largest id in the dump ({seen})")
    if vocab == seen:
        print(f"WARNING: sizing the embedding to the {seen} ids this dump uses. The full "
              f"vocabulary is larger, and characters outside it will be unembeddable. Pass "
              f"--vocab-size, or re-dump with a meta.json that carries it.", flush=True)
    n_valid = max(1, int(len(rows) * args.valid_frac))
    # Held out from the tail, which is a different manifest -- a harder and fairer split than
    # a random one, where near-duplicate sentences would straddle it.
    train_rows, valid_rows = rows[:-n_valid], rows[-n_valid:]

    train = DataLoader(TeacherDump(dump, train_rows), batch_size=args.batch, shuffle=True,
                       collate_fn=collate, drop_last=True)
    valid = DataLoader(TeacherDump(dump, valid_rows), batch_size=args.batch, shuffle=False,
                       collate_fn=collate)

    dev = torch.device(args.device)
    model = CharStudent(vocab_size=vocab, n_taps=len(meta["layers"]),
                        teacher_hidden=meta["hidden"], d_model=args.d_model,
                        n_layers=args.layers, tap_rank=args.tap_rank or None,
                        tap_depth=args.tap_depth).to(dev)
    sizes = model.n_parameters()
    print(f"student {sizes['total'] / 1e6:.2f}M (body {sizes['body'] / 1e6:.2f}M, "
          f"taps {sizes['taps'] / 1e6:.2f}M)  vocab {vocab}  "
          f"train {len(train_rows)} valid {len(valid_rows)}  device {dev}\n"
          f"taps read student layers {model.tap_from}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * max(1, len(train))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.1)

    def evaluate(loader) -> tuple[float, list[float]]:
        model.eval()
        se = sd = None
        with torch.no_grad():
            for ids, pad, teacher in loader:
                ids, pad = ids.to(dev), pad.to(dev)
                teacher = teacher.to(dev).float()
                pred = model(ids, pad)
                a, b = fev(pred, teacher, ~pad)
                se = a if se is None else se + a
                sd = b if sd is None else sd + b
        per_layer = (1 - se / sd.clamp(min=1e-9)).tolist()
        overall = float(1 - se.sum() / sd.sum().clamp(min=1e-9))
        return overall, per_layer

    t0 = time.perf_counter()
    best = -1e9
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for ids, pad, teacher in train:
            ids, pad = ids.to(dev), pad.to(dev)
            teacher = teacher.to(dev).float()
            pred = model(ids, pad)
            keep = (~pad)[:, None, :, None]
            loss = (((pred - teacher) ** 2) * keep).sum() / (keep.sum() * pred.shape[1] *
                                                             pred.shape[-1]).clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach())
            n += 1
        overall, per_layer = evaluate(valid)
        print(f"epoch {epoch:3d}  train mse {total / max(n, 1):.4f}  valid fev {overall:+.3f}  "
              f"L8 {per_layer[0]:+.3f} L14 {per_layer[len(per_layer) // 2]:+.3f} "
              f"L20 {per_layer[-1]:+.3f}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        if overall > best:
            best = overall
            out = Path(args.out or dump)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "args": vars(args), "meta": meta,
                        "vocab_size": vocab, "valid_fev": overall,
                        "valid_fev_per_layer": per_layer}, out / "student.pt")
    print(f"best valid fev {best:+.3f}")


if __name__ == "__main__":
    main()
