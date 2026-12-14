# `tests/test_smoke.py` — unit tests for the Transformer

Run: `pytest` (or `pytest -q`) from the project root. Current status: **18 passed**.

Tests target **`fixit/model.py`** (v1, `FixItModel`), not `model2.py`.

---

## 6.1 Embeddings
| Test | Checks |
|---|---|
| `test_emb_shape` | `(2, 5)` ids → `(2, 5, 16)` vectors |
| `test_emb_same_letter_different_seat_differs` | same char at two positions gives different vectors (position embedding works) |
| `test_emb_pad_card_is_zero` | the `<PAD>` embedding row is all zeros |
| `test_emb_too_long_raises` | sequence longer than `max_len` → `ValueError` |

## 6.2 Attention
| Test | Checks |
|---|---|
| `test_attention_hand_example` | numeric result matches a hand calculation (weights ≈ 0.804 / 0.196) |
| `test_attention_rows_sum_to_one` | output shapes and that softmax rows sum to 1 |
| `test_causal_mask_blocks_future` | weights above the diagonal are exactly 0 |
| `test_padding_mask_ignores_pad` | weights on pad positions are exactly 0 |

## 6.3 Multi-head attention
| Test | Checks |
|---|---|
| `test_mha_same_size_in_and_out` | `(B, L, D)` in → `(B, L, D)` out |
| `test_mha_cross_shape` | cross-attention shapes, and `last_weights` is `(B, H, Lq, Lk)` |
| `test_mha_card_must_cut_evenly` | `d_model=16, n_heads=5` → `ValueError` |
| `test_mha_no_peeking` | changing the last token doesn't change earlier outputs under a causal mask |

## 6.4 Encoder
| Test | Checks |
|---|---|
| `test_encoder_shape` | output shape `(B, S, D)` |
| `test_encoder_padding_changes_nothing` | adding padding doesn't change outputs for real tokens |

## 6.5 / 6.6 Full model
| Test | Checks |
|---|---|
| `test_model_output_shape` | logits `(B, T, V)` |
| `test_model_decoder_cannot_see_future` | changing the last decoder input doesn't affect earlier logits |
| `test_generate_stops_and_shapes` | generated length ≤ `max_new`, probabilities in (0, 1] |
| `test_copy_test_model_can_learn` | after 150 Adam steps on 3 tiny sequences, the model learns to **copy** src→tgt — proves gradients flow end-to-end |

## Why `from fixit.model import ...` works here
`pytest` run from the root adds the root to `sys.path` (rootdir/conftest handling), so the
`fixit` package is importable.

## Suggested additions
- Same tests for `fixit/model2.py` (the model actually trained).
- Small tests for `noise.py` (each error function on a known sentence), `tokenizer.py`
  (encode/decode round-trip) and `evaluate.py` (scores on hand-made rows).
