# `fixit/model2.py` — Transformer v2 (used for training)

The same encoder–decoder idea as [model.md](model.md) — read that first for the concepts
(embeddings, attention, masks, multi-head, encoder, decoder, greedy generation). This page
covers what is **different** in v2. `train.py` imports `TransformerModel` from here.

Run: `python -m fixit.model2` — forward pass with `verbose=True` printing every shape.

---

## Building blocks

| v2 name | v1 equivalent | Notes |
|---|---|---|
| `Embeddings` | `Embeddings` | adds `verbose` printing |
| `padding_mask`, `causal_mask` | same | uses `unsqueeze` instead of `[:, None, None, :]` — same result |
| `scaled_dot_product_attention(Q, K, V, mask, dropout)` | `attention` | **applies dropout to the attention weights** |
| `MultiHeadAttention(d_model, num_heads)` | `MultiHeadAttention(d_model, n_heads)` | returns `(output, weights)` instead of storing `last_weights`; uses `assert` instead of `ValueError` |
| `FeedForward` | `FeedForward` | written with explicit `linear1/linear2` |
| `EncoderLayer`, `Encoder` | same | **post-norm**, returns per-layer weights, **no final LayerNorm** |
| `DecoderLayer`, `Decoder` | same | **post-norm**, returns self- and cross-attention weights |
| `TransformerModel` | `FixItModel` | different argument names and defaults |

## Key difference 1 — post-norm vs pre-norm

v2 (original 2017 paper style):
```python
X = norm1(X + drop(attn(X)))
X = norm2(X + drop(ff(X)))
```
v1 (pre-norm, GPT-2 style):
```python
x = x + drop(attn(norm1(x)))
x = x + drop(ff(norm2(x)))
```
Post-norm can be less stable for deep models and often wants a learning-rate warm-up.
With 3 layers and LR 5e-4 it usually trains fine.

## Key difference 2 — argument names

```python
TransformerModel(vocab_size, d_model=64, num_heads=4, d_ff=256,
                 num_enc_layers=3, num_dec_layers=3, max_len=256, pad_id=0, dropout=0.1)
```
`train.py`'s `CONFIG` uses these names (`num_heads`, `num_enc_layers`, …), so a checkpoint
from `train.py` can only be loaded into `TransformerModel`, **not** `FixItModel`.

## Key difference 3 — `generate`

```python
ids = model.generate(src, bos_id, eos_id, max_new=20)
```
- returns **only ids** (no probabilities)
- calls `self.eval()` itself (side effect: if you call it mid-training, remember to call
  `model.train()` again — `train.py` does this at the start of each epoch)
- default `max_new=20` is short; `train.py` passes `max_new=200`

## Verbose mode
`model(src, tgt_in, verbose=True)` prints the shape after each stage — useful for learning
and debugging shape errors.

## Which model should I use?
- Training / inference: `model2.TransformerModel` (that's what the checkpoint matches).
- Tests: currently only cover `model.FixItModel`. Consider adding tests for `model2` too.
