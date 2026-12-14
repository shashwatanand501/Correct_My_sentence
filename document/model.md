# `fixit/model.py` — FixIt Transformer v1 (from scratch)

An **encoder–decoder Transformer** (same family as the original "Attention Is All You Need"
model), written without `nn.Transformer`. The **encoder** reads the wrong sentence; the
**decoder** writes the corrected sentence one character at a time.

This version is what `tests/test_smoke.py` tests. `train.py` uses `model2.py` instead — see
[model2.md](model2.md) for the differences.

Run: `python -m fixit.model` — prints parameter count and shapes for an untrained model.

Shape letters: **B** batch, **S** source length, **T** target length, **L** any length,
**D** `d_model`, **H** heads, **d_k** = D / H, **V** vocab size.

---

## 6.1 `Embeddings(vocab_size, d_model, max_len=256, pad_id=0, dropout=0.1)`
`ids (B, L) → vectors (B, L, D)`
- `self.tok`: learned vector per character. `padding_idx=pad_id` keeps the `<PAD>` vector at
  zero and never updates it.
- `self.pos`: learned vector per **position** 0..max_len-1. Attention itself ignores order,
  so this is how the model knows that "ab" ≠ "ba".
- output = `tok(ids) + pos(positions)`, then dropout.
- Raises `ValueError` if `L > max_len`.

## 6.2 Attention and masks

### `attention(q, k, v, mask=None)`
```
weights = softmax( q · kᵀ / √d_k )      # (…, Lq, Lk) — each row sums to 1
output  = weights · v                   # (…, Lq, dv)
```
- Each query position scores every key position; higher score = "look here more".
- Dividing by `√d_k` stops the scores getting huge, which would make softmax too peaky.
- `mask`: `True` = allowed, `False` = blocked. Blocked scores become `-inf` → weight 0.
- Returns `(output, weights)`.

### `padding_mask(ids, pad_id=0)` → `(B, 1, 1, L)`
`False` where the token is `<PAD>`, so nobody attends to empty seats. The extra dims let it
broadcast across heads and query positions.

### `causal_mask(L)` → `(1, 1, L, L)`
Lower-triangular: position *i* may see 0..*i* only. Used in the decoder so it can't
"cheat" by looking at characters it hasn't written yet.

## 6.3 `MultiHeadAttention(d_model, n_heads, dropout=0.1)`
- `wq, wk, wv`: project input into queries, keys, values.
- `_split`: `(B, L, D) → (B, H, L, d_k)` — cut each vector into H smaller heads.
- Run `attention` in every head in parallel (each head can learn a different pattern).
- `_merge`: back to `(B, L, D)`, then `wo` mixes heads.
- `forward(x_q, x_kv, mask)`: self-attention when `x_q is x_kv`; cross-attention when queries
  come from the decoder and keys/values from the encoder.
- `self.last_weights` stores the last attention weights (detached) — handy for visualisation.
- Raises `ValueError` if `d_model % n_heads != 0`.

## 6.4 Encoder

### `FeedForward(d_model, d_ff)`
Per-position MLP: `Linear(D→d_ff) → ReLU → Dropout → Linear(d_ff→D)`.

### `EncoderLayer` — **pre-norm** residual block
```python
x = x + drop(attn(norm1(x), norm1(x), src_mask))   # look at each other
x = x + drop(ff(norm2(x)))                          # think alone
```
Pre-norm (LayerNorm *before* each sub-layer) trains more stably than the original post-norm.

### `Encoder`
`Embeddings → N × EncoderLayer → final LayerNorm` → `memory (B, S, D)`.

## 6.5 Decoder

### `DecoderLayer` — three sub-layers, all pre-norm
1. **masked self-attention** over what has been written so far (`tgt_mask`)
2. **cross-attention**: queries from the decoder, keys/values from encoder `memory`
   (`src_mask` hides source padding) — this is how it "reads" the wrong sentence
3. **feed-forward**

### `Decoder`
`Embeddings → N × DecoderLayer → final LayerNorm` → `(B, T, D)`.

## 6.6 `FixItModel`
Defaults: `d_model=128, n_heads=4, d_ff=512, 3 encoder + 3 decoder layers`.

- `make_masks(src, tgt_in)`: `src_mask = padding_mask(src)`;
  `tgt_mask = padding_mask(tgt_in) & causal_mask(T)` → `(B, 1, T, T)`.
- `forward(src, tgt_in)` → **logits** `(B, T, V)`: one score per vocab character at every
  target position. Feed to `cross_entropy` with `tgt_out`.
- `generate(src, bos_id, eos_id, max_new=200)` — **greedy decoding**:
  1. encode the source once
  2. start with `[<bos>]`
  3. loop: run decoder, take the last position's softmax, pick the max-prob char, append
  4. a finished sentence (hit `<eos>`) gets `<pad>` afterwards; stop when all are done
  5. returns `(ids without <bos>, probability of each picked char)` — the probabilities
     can be used as a confidence score.

## `count_params(model)`
Total number of trainable numbers.

## Notes
- `generate` recomputes the whole decoder each step (no KV cache): simple, O(T²), fine for
  ≤ 200 chars.
- `generate` is decorated with `@torch.no_grad()` but does **not** call `model.eval()` —
  call it yourself first or dropout will make outputs random.
