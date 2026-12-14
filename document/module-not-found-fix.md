# Fix: `ModuleNotFoundError: No module named 'evaluate'`

## The error

```
File ".../fixit/dataset.py", line 5, in <module>
    from evaluate import load_rows
ModuleNotFoundError: No module named 'evaluate'
```

It appeared when running `python train.py`, `python -m fixit.dataset`,
`python -m fixit.baselines` and `python -m fixit.tokenizer`.

## Why it happened

Three files imported the evaluator as a **top-level module**:

```python
from evaluate import load_rows          # fixit/dataset.py, baselines.py, tokenizer.py
```

Python looks up `evaluate` in `sys.path`. When you run from the project root,
`sys.path` has the root folder (`Correct_My_sentence/`), **not** `fixit/`. There is no
`evaluate.py` in the root, so the import fails.

It only "worked" if you `cd fixit` and ran `python dataset.py` — but then
`train.py` (which imports `fixit.dataset`) would break instead. You can't satisfy both.

> ⚠️ Extra danger: there is a popular PyPI package called `evaluate` (by Hugging Face).
> If it were ever installed, `from evaluate import load_rows` would silently import the
> wrong library and fail in a much more confusing way.

## The fix

Use the **package-qualified** import everywhere:

| File | Before | After |
|---|---|---|
| `fixit/dataset.py` (top) | `from evaluate import load_rows` | `from fixit.evaluate import load_rows` |
| `fixit/dataset.py` (`__main__`) | `from tokenizer import CharTokenizer` | `from fixit.tokenizer import CharTokenizer` |
| `fixit/baselines.py` (`__main__`) | `from evaluate import ...` | `from fixit.evaluate import ...` |
| `fixit/tokenizer.py` (`__main__`) | `from evaluate import load_rows` | `from fixit.evaluate import load_rows` |

Also:
- `train.py` docstring said `python -m fixit.train`, but `train.py` lives in the root —
  corrected to `python train.py`.
- `pypdf` (used by `extract_pdf.py`) was missing from `requirements.txt` — added.

## The rule to remember

1. Inside the `fixit` package, always import siblings as `from fixit.xxx import ...`.
2. Always run from the project root.
3. Run package files as modules: `python -m fixit.dataset`, not `python fixit/dataset.py`.
   `-m` puts the current directory (the root) on `sys.path`, so `fixit` is importable.

## Verified after the fix

```
python -c "import train"   → OK
python -m fixit.baselines  → prints identity / dedupe_words reports
python -m fixit.dataset    → prints batch shapes
pytest                     → 18 passed
```
