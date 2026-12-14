# `fixit/evaluate.py` — loading splits and scoring correctors

A small, dependency-free module (only standard library). Used by `dataset.py`,
`tokenizer.py`, `baselines.py` and `train.py`.

> This is the module behind the old `No module named 'evaluate'` error. Always import it as
> `from fixit.evaluate import ...`. See [module-not-found-fix.md](module-not-found-fix.md).

---

## `load_rows(path) -> list[dict]`

Reads a split CSV into a list of dicts:

```python
[{"wrong": "She are happy.", "right": "She is happy.", "error": "agreement"}, ...]
```

Uses `encoding="utf-8-sig"` so the BOM written by the other scripts is stripped (otherwise
the first column name would be `"﻿wrong"`).

## `evaluate(correct_fn, rows) -> dict`

`correct_fn` is **any function `str -> str`** — a baseline, a regex, or the trained model
wrapped as a function. For each row it calls `pred = correct_fn(row["wrong"])` and counts:

| Counter | Meaning |
|---|---|
| `total[err]` | rows of each error type |
| `correct[err]` | rows where `pred == row["right"]` exactly |
| `none_rows` | rows that were already correct |
| `changed_none` | of those, how many the corrector changed (a false alarm) |

Returns:

```python
{
  "overall":      fraction of all rows fixed exactly,
  "by_error":     {"agreement": 0.0, "drop_article": 0.0, "none": 1.0, "repeat_word": 0.99},
  "false_change": changed_none / none_rows   # lower is better
}
```

Scoring is **exact string match** — one wrong character = wrong.

## `print_report(name, result)`

Pretty-prints the dict above:

```
=== dedupe_words ===
overall        53.9%
false_change    0.0%
  agreement       0.0%
  drop_article    0.0%
  none          100.0%
  repeat_word    99.1%
```

## Scoring the trained model

```python
from fixit.evaluate import load_rows, evaluate, print_report
from train import correct          # model + tokenizer -> corrected string

rows = load_rows("data/processed/splits/val.csv")
print_report("model", evaluate(lambda s: correct(model, tok, s), rows))
```
