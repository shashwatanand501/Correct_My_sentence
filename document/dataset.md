# `fixit/dataset.py` — from CSV rows to tensor batches

Bridges the data (CSV of strings) and the model (padded integer tensors).

Run: `python -m fixit.dataset` — prints the shapes of one batch of 4.

---

## `PairDataset(rows, tokenizer)` — a `torch.utils.data.Dataset`
- `__len__` → number of rows.
- `__getitem__(i)` → `(src, tgt)`:
  - `src` = `tokenizer.encode(row["wrong"])` as a `LongTensor` → `<bos> wrong <eos>`
  - `tgt` = `tokenizer.encode(row["right"])` as a `LongTensor` → `<bos> right <eos>`

Sentences have different lengths, so the tensors differ in length too.

## `make_collate(pad_id)` → `collate(batch)`
The DataLoader gives a list of `(src, tgt)` pairs; `collate` combines them:

1. `pad_sequence(..., batch_first=True, padding_value=pad_id)` — pads every sequence with
   `<PAD>` to the longest one in the batch → `src (B, S)`, `tgt (B, T)`.
2. **Teacher forcing shift**:

```
tgt     : <bos> T  h  e  .  <eos>
tgt_in  : <bos> T  h  e  .           ← what the decoder READS   (tgt[:, :-1])
tgt_out :       T  h  e  .  <eos>    ← what it must PREDICT     (tgt[:, 1:])
```

At position *i* the decoder sees `tgt_in[:i+1]` and must output `tgt_out[i]`
(= the next character).

Returns `(src, tgt_in, tgt_out)`.

It's a closure (function returning a function) so `pad_id` is baked in, since
`DataLoader` calls `collate_fn(batch)` with only one argument.

## `make_loader(path, tokenizer, batch_size=64, shuffle=True)`
`load_rows(path)` → `PairDataset` → `DataLoader` with the collate above.
Use `shuffle=True` for training, `False` for validation.

## Example output
```
batches per epoch (bs=4): 14072
src     shape: (4, 123)
tgt_in  shape: (4, 119)
tgt_out shape: (4, 119)
```
`src` and `tgt` lengths differ because the wrong sentence may be longer (repeated word) or
shorter (dropped article) — that's fine for an encoder-decoder.

## Fix applied
- `from evaluate import load_rows` → `from fixit.evaluate import load_rows`
- `from tokenizer import CharTokenizer` → `from fixit.tokenizer import CharTokenizer`
- (`import math` is unused and can be removed.)
