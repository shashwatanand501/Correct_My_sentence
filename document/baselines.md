# `fixit/baselines.py` — simple correctors to beat

Before trusting a neural model, measure what trivial rules achieve. If the model can't beat
these, something is wrong.

Run: `python -m fixit.baselines`  (needs `data/processed/splits/val.csv`)

---

## `identity(s)`
Returns the sentence unchanged. Its score equals the share of `"none"` rows (≈15%),
and its `false_change` is always 0%. This is the absolute floor.

## `dedupe_words(s)`
```python
re.sub(r"\b(\w+) \1\b", r"\1", s, flags=re.IGNORECASE)
```
Finds a word followed by a space and the **same word** again (case-insensitive, thanks to
the back-reference `\1` + `IGNORECASE`) and keeps one copy. Fixes `repeat_word` errors
almost perfectly; does nothing for the other types.

Edge case: it would also "fix" legitimate repeats such as *"had had"* or *"that that"*,
which is why `repeat_word` is ~99% and not 100%... and why it could cause false changes on
some real text.

## `__main__`
Loads val rows and prints a report for both baselines. Last measured:

| Baseline | overall | agreement | drop_article | none | repeat_word |
|---|---|---|---|---|---|
| identity | 14.4% | 0% | 0% | 100% | 0% |
| dedupe_words | 53.9% | 0% | 0% | 100% | 99.1% |

So the trained model should clearly beat **53.9%** overall, and especially score well on
`agreement` and `drop_article`, which no baseline handles.

## Fix applied
The import was changed from `from evaluate import ...` to `from fixit.evaluate import ...`.
