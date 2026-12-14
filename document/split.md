# `fixit/split.py` — train / val / test split

**Pipeline step 4.**

Run: `python -m fixit.split`
Input: `data/processed/pairs.csv`
Output: `data/processed/splits/train.csv`, `val.csv`, `test.csv`

---

## Constants
- `SEED = 42` — same shuffle every run.
- `FIELDNAMES = ["wrong", "right", "error"]` — column order of the outputs.

## `build_split(csv_path, out_dir, seed)`

1. Reads all rows of `pairs.csv` into memory.
2. Shuffles them with `random.Random(seed)` (does not touch the global random state).
3. Cuts by position:

| Split | Share | Used for |
|---|---|---|
| train | 90% | learning weights |
| val | 5% | choosing the best epoch (checkpoint), quick checks, baselines |
| test | 5% | final, untouched score — look at it rarely |

4. Writes each split as CSV and prints row counts plus how many rows are `"none"`
   (should be ≈15% in each, confirming the shuffle mixed things well).

## Why there is no leakage
Each clean sentence produced exactly one row in `pairs.csv`, and duplicates were removed
in `clean_dataset.py`. So splitting rows = splitting sentences: the same sentence can never
be in both train and test.

## Note
Re-running `noise.py` or `split.py` changes the splits. If you retrain, regenerate
`vocab.json` too (`python -m fixit.tokenizer`) since it is built from `train.csv`.
