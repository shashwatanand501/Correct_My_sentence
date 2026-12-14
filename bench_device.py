"""CPU vs MPS (AMD GPU) speed test on the real model.  Run:  python bench_device.py"""

import time

import torch

from fixit.tokenizer import CharTokenizer
from fixit.dataset import make_loader
from fixit.model2 import TransformerModel
from train import CONFIG, BATCH_SIZE, LR, CLIP, TRAIN, VOCAB, compute_loss

tok = CharTokenizer.load(VOCAB)
loader = make_loader(TRAIN, tok, BATCH_SIZE, shuffle=False)
batches = [b for _, b in zip(range(30), loader)]  # the same 30 batches for both
WARMUP = 5


def sync(device):
    if device == "mps":
        torch.mps.synchronize()  # wait for the GPU to really finish


def bench(device):
    torch.manual_seed(0)
    model = TransformerModel(vocab_size=len(tok.vocabulary), pad_id=tok.pad_id, **CONFIG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()
    start = None
    for i, (src, tgt_in, tgt_out) in enumerate(batches):
        if i == WARMUP:  # skip warm-up batches
            sync(device)
            start = time.time()
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        loss = compute_loss(model, src, tgt_in, tgt_out, tok.pad_id)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
    sync(device)
    per = (time.time() - start) / (len(batches) - WARMUP)
    print(f"{device:4}  {per:.3f} s/batch  →  ~{per * len(loader) / 60:.1f} min per epoch  (last loss {loss.item():.3f})")


if __name__ == "__main__":
    torch.set_num_threads(6)
    bench("cpu")
    if torch.backends.mps.is_available():
        bench("mps")
