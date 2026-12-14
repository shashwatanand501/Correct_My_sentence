# `train.py` — teaching the model

Lives in the **project root** (not in `fixit/`).

Run: `python train.py` from the project root.
Needs: `data/processed/vocab.json`, `data/processed/splits/train.csv`, `val.csv`.
Writes: `models/fixit.pt` (best checkpoint).

Imports: `fixit.tokenizer.CharTokenizer`, `fixit.dataset.make_loader`,
`fixit.evaluate.load_rows`, `fixit.model2.TransformerModel`.

---

## Settings

| Name | Value | Meaning |
|---|---|---|
| `CONFIG` | d_model 128, 4 heads, d_ff 512, 3+3 layers, max_len 256, dropout 0.1 | model size, saved inside the checkpoint so it can be rebuilt |
| `BATCH_SIZE` | 64 | sentences per step |
| `LR` | 5e-4 | AdamW learning rate |
| `EPOCHS` | 10 | full passes over the training set |
| `CLIP` | 1.0 | max gradient norm |
| `LOG_EVERY` | 100 | print progress every N batches |
| `MAX_BATCHES` | `None` | set e.g. `200` for a quick smoke run |

## 1. `compute_loss(model, src, tgt_in, tgt_out, pad_id)`
- `logits = model(src, tgt_in)` → `(B, T, V)`
- flatten to `(B·T, V)` and `(B·T,)`, then `F.cross_entropy(..., ignore_index=pad_id)`
- padding positions are not graded

An untrained model guesses uniformly, so the first loss should be ≈ `ln(V)` (≈ 4.52 for the current V = 92).
The script prints this expected value so you can sanity check.

## 2. `train_one_epoch(model, loader, opt, pad_id, epoch)`
For each batch:
```
loss = compute_loss(...)
opt.zero_grad()     # clear old gradients
loss.backward()     # compute gradients
clip_grad_norm_     # cap their size
opt.step()          # update weights
```
Prints running average loss, elapsed minutes and ETA every `LOG_EVERY` batches.
`model.train()` turns dropout ON. Returns average loss.

## 3. `evaluate_loss(model, loader, pad_id)`
`@torch.no_grad()` + `model.eval()` (dropout OFF). Average loss over the validation set,
no weight updates.

## 4. `correct(model, tok, sentence, max_new=200)` / `show_samples(model, tok, rows)`
`correct` encodes a sentence, runs `model.generate`, decodes the result — this is the
inference function you'd use in an API.
`show_samples` prints wrong / model / right with ✅ or ❌ for 3 validation rows that contain
an error, so you can *see* progress each epoch.

## 5. `main()`
1. Seed 42, `torch.set_num_threads(6)`.
2. Load tokenizer, train & val loaders, 3 sample rows.
3. Build `TransformerModel(vocab_size=len(tok.vocabulary), pad_id=tok.pad_id, **CONFIG)`, AdamW.
4. For each epoch: train → val loss → if best so far, save checkpoint → show samples.

### Checkpoint contents (`models/fixit.pt`)
```python
{"model": state_dict, "config": CONFIG, "vocab": "data/processed/vocab.json",
 "epoch": int, "val_loss": float}
```

### Loading it later
```python
import torch
from fixit.model2 import TransformerModel
from fixit.tokenizer import CharTokenizer
from train import correct

ckpt = torch.load("models/fixit.pt")
tok = CharTokenizer.load(ckpt["vocab"])
model = TransformerModel(vocab_size=len(tok.vocabulary), pad_id=tok.pad_id, **ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()
print(correct(model, tok, "She are happy."))
```

## Notes
- Runs on CPU only (no `.to(device)`). On an Apple-silicon Mac you could move the model and
  batches to `"mps"` for a speed-up.
- About 14k batches/epoch at bs=4 → ~880 batches/epoch at bs=64.
- The old docstring said `python -m fixit.train`; it was corrected to `python train.py`.
