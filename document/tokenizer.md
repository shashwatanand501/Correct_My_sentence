# `fixit/tokenizer.py` — characters ↔ integer IDs

Neural networks work on numbers. `CharTokenizer` maps **each character** to an integer and
back. Character-level is a good fit for grammar fixing: the vocabulary is tiny (92
symbols), and there are never unknown *words*.

Run: `python -m fixit.tokenizer` — builds the vocab from `train.csv` and **overwrites**
`data/processed/vocab.json`.

---

## Special tokens

| Token | ID | Purpose |
|---|---|---|
| `<PAD>` | 0 | fills empty positions so sentences in a batch have equal length |
| `<BOS>` | 1 | "beginning of sentence" — the decoder's first input |
| `<EOS>` | 2 | "end of sentence" — tells generation to stop |
| `<UNK>` | 3 | any character not seen in training (e.g. `é`) |

They are always first, so their IDs are fixed at 0–3. The model code relies on
`pad_id = 0` by default.

## `CharTokenizer(vocabulary)`
- `vocabulary`: any iterable of characters (a set from the data, or the list in vocab.json).
- Builds `self.vocabulary = SPECIAL_TOKENS + sorted(characters)` — sorting makes IDs
  deterministic.
- `self.stoi` (string → id) and `self.itos` (id → string) dictionaries.
- `pad_id`, `bos_id`, `eos_id`, `unk_id` attributes.

## `encode(sentence, add_special_tokens=True) -> list[int]`
Each char → id (`unk_id` if unknown), wrapped in `[bos] ... [eos]`.

```python
tok.encode("Hi.")   # [1, 24, 53, 10, 2]   (exact numbers depend on vocab)
```

## `decode(ids) -> str`
- stops at the first `<EOS>`
- skips `<PAD>` and `<BOS>`
- `<UNK>` decodes as the literal text `"<UNK>"`

## `save(path)` / `load(path)` (classmethod)
Saves the vocabulary list as JSON; `load` rebuilds an identical tokenizer.
**The model and tokenizer must use the same vocab.json** — if you rebuild the vocab after
training, the saved model's IDs no longer match.

## `__main__` steps
1. Build the char set from `wrong` and `right` columns of `train.csv`.
2. Print vocab size and special IDs.
3. Round-trip test on the first row (`Match: True` expected).
4. Unknown-char test with `"café"`.
5. Save to `vocab.json`, reload, compare.

## Fix applied
`from evaluate import load_rows` → `from fixit.evaluate import load_rows`.
