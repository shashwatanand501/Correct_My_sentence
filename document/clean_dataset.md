# `fixit/clean_dataset.py` — keep only good, unique sentences

**Pipeline step 2.** Takes the raw sentences from the PDFs and keeps only clean, short,
well-formed, unique ones. These become the "right" side of training pairs, so quality here
directly limits model quality.

Run: `python -m fixit.clean_dataset`
Input: `data/interim/big_sentences.csv`
Output: `data/processed/clean.csv` (single column: `sentence`)

---

## `clean(s) -> str`

Normalises one string:
1. Non-string input (e.g. `None`) → `""`.
2. Curly single quotes `‘ ’` → `'`.
3. Curly double quotes `“ ”` → `"`.
4. Any run of whitespace → single space; strip ends.

## `is_good(s) -> bool`

A sentence is kept only if **all** of these pass:

| Rule | Why |
|---|---|
| not empty | obvious |
| ≤ 120 characters | keeps sequences short for a char-level model (max_len is 256) |
| 5–25 words | removes fragments like `"Mr."` and very long sentences |
| first char is uppercase | looks like a real sentence start |
| last char is `.`, `!` or `?` | ends like a sentence |
| only letters and ` ,;'-.!?` | drops digits, quotes `"`, brackets, colons, etc. → small, clean vocabulary |
| no ALL-CAPS word of 2+ letters | removes headings like `CHAPTER`, shouting |
| no `letter- lowercase` pattern | removes broken hyphenation from PDFs (`"some- thing"`) |

Note: because `"` is not allowed, any sentence containing dialogue quotes is dropped.

## `build_clean(csv_path, out, big_txt=None)`

1. Reads the input CSV with `csv.DictReader`.
2. For each row: `clean()` the `sentence`, skip if not `is_good()`.
3. De-duplicates **case-insensitively** (`casefold()`), keeping the first occurrence.
4. Tracks per-PDF stats (`total` rows, `kept` rows).
5. Writes a proper CSV (header `sentence`, quoted as needed so commas inside sentences are safe).
6. Prints: `rows → good → unique`, then per-PDF keep percentage.

### Notes
- The default arguments (`res/big_sentences.csv`, `data/clean.txt`) are outdated; the
  `__main__` block passes the correct paths. If you call `build_clean()` from other code,
  pass the paths explicitly.
- `big_txt` and the imported `Counter` are unused.
