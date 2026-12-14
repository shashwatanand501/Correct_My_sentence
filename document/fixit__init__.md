# `fixit/__init__.py`

**Content:** empty file (0 lines).

## Purpose

Its presence turns the `fixit/` folder into a **Python package**. That is what makes these
work from the project root:

```python
from fixit.tokenizer import CharTokenizer
from fixit.dataset import make_loader
```

and what makes `python -m fixit.noise` possible.

## Should I put anything in it?

Not needed. Optionally you could re-export common names, e.g.

```python
from fixit.tokenizer import CharTokenizer
from fixit.evaluate import load_rows, evaluate
```

so users can write `from fixit import CharTokenizer`. Avoid importing `torch`-heavy modules
here, because every `import fixit.anything` would then pay that import cost.

**Do not delete this file** — imports such as `fixit.evaluate` rely on it.
