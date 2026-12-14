"""M7: teach the model.  Run from the project root:  python train.py"""

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from fixit.tokenizer import CharTokenizer
from fixit.dataset import make_loader
from fixit.evaluate import load_rows
from fixit.model2 import TransformerModel

# ---------------------------------------------------------------- settings
CONFIG = dict(  # the size of the model (saved with it, so the API can rebuild it)
    d_model=128,
    num_heads=4,
    d_ff=512,
    num_enc_layers=3,
    num_dec_layers=3,
    max_len=256,
    dropout=0.1,
)
BATCH_SIZE = 64  # sentences per step
LR = 5e-4  # how big each nudge is
EPOCHS = 10  # how many times we go through all the training data
CLIP = 1.0  # cap on the size of one nudge
LOG_EVERY = 100  # print progress every N batches
MAX_BATCHES = None  # set to e.g. 200 for a quick test run; None = full epoch
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"  # AMD GPU via Apple's MPS, else CPU

VOCAB = "data/processed/vocab.json"
TRAIN = "data/processed/splits/train.csv"
VAL = "data/processed/splits/val.csv"
CKPT = Path("models/fixit.pt")


# ---------------------------------------------------------------- 1. how wrong?
def compute_loss(model, src, tgt_in, tgt_out, pad_id):
    logits = model(src, tgt_in)  # (B, T, V): a score for every letter
    V = logits.size(-1)
    return F.cross_entropy(
        logits.reshape(-1, V),  # (B*T, V)   every position = one row
        tgt_out.reshape(-1),  # (B*T,)     the right letter per row
        ignore_index=pad_id,  # don't grade empty seats
    )


# ---------------------------------------------------------------- 2. one pass over the training data
def train_one_epoch(model, loader, opt, pad_id, epoch):
    model.train()  # dropout ON
    total, count = 0.0, 0
    start = time.time()
    n_batches = len(loader) if MAX_BATCHES is None else min(MAX_BATCHES, len(loader))

    for i, (src, tgt_in, tgt_out) in enumerate(loader, start=1):
        src, tgt_in, tgt_out = src.to(DEVICE), tgt_in.to(DEVICE), tgt_out.to(DEVICE)
        loss = compute_loss(model, src, tgt_in, tgt_out, pad_id)

        opt.zero_grad()  # clear old nudges
        loss.backward()  # work out the nudges
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)  # no giant jumps
        opt.step()  # apply the nudges

        total += loss.item()
        count += 1

        if i % LOG_EVERY == 0 or i == n_batches:
            spent = time.time() - start
            eta = spent / i * (n_batches - i)
            print(
                f"  epoch {epoch}  batch {i:>5}/{n_batches}  "
                f"loss {total / count:.3f}  ({spent / 60:.1f} min, ~{eta / 60:.1f} min left)"
            )

        if i == n_batches:
            break

    return total / count


# ---------------------------------------------------------------- 3. check on val (no learning)
@torch.no_grad()
def evaluate_loss(model, loader, pad_id):
    model.eval()  # dropout OFF
    total, count = 0.0, 0
    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(DEVICE), tgt_in.to(DEVICE), tgt_out.to(DEVICE)
        total += compute_loss(model, src, tgt_in, tgt_out, pad_id).item()
        count += 1
    return total / count


# ---------------------------------------------------------------- 4. look at real corrections
def correct(model, tok, sentence, max_new=200):
    src = torch.tensor([tok.encode(sentence)], dtype=torch.long, device=DEVICE)
    ids = model.generate(src, bos_id=tok.bos_id, eos_id=tok.eos_id, max_new=max_new)
    return tok.decode(ids[0].tolist())


def show_samples(model, tok, rows):
    for r in rows:
        out = correct(model, tok, r["wrong"])
        mark = "✅" if out == r["right"] else "❌"
        print(f"    wrong: {r['wrong']}")
        print(f"    model: {out}  {mark}")
        print(f"    right: {r['right']}\n")


# ---------------------------------------------------------------- 5. put it all together
def main():
    torch.manual_seed(42)
    torch.set_num_threads(6)  # your Mac has 6 cores
    print("training on:", DEVICE)

    tok = CharTokenizer.load(VOCAB)
    train_loader = make_loader(TRAIN, tok, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(VAL, tok, BATCH_SIZE, shuffle=False)
    sample_rows = [r for r in load_rows(VAL) if r["error"] != "none"][:3]

    model = TransformerModel(
        vocab_size=len(tok.vocabulary), pad_id=tok.pad_id, **CONFIG
    ).to(DEVICE)  # model and data must be on the same device
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"vocab {len(tok.vocabulary)} | params {n_params:,} | "
        f"train batches/epoch {len(train_loader)} | start loss should be ≈ ln({len(tok.vocabulary)}) "
        f"= {math.log(len(tok.vocabulary)):.2f}\n"
    )

    CKPT.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, opt, tok.pad_id, epoch)
        val_loss = evaluate_loss(model, val_loader, tok.pad_id)
        minutes = (time.time() - t0) / 60

        print(
            f"\nepoch {epoch}: train {train_loss:.3f} | val {val_loss:.3f} | {minutes:.1f} min"
        )

        if val_loss < best:  # only keep the BEST model
            best = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": CONFIG,
                    "vocab": VOCAB,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                CKPT,
            )
            print(f"  💾 saved {CKPT} (best val so far)")

        show_samples(model, tok, sample_rows)

    print(f"done. best val loss {best:.3f} → {CKPT}")


if __name__ == "__main__":
    main()
