# `fixit/noise.py` — create (wrong, right) training pairs

**Pipeline step 3.** We only have correct sentences, so we **break them on purpose**.
The model then learns to undo the damage.

Run: `python -m fixit.noise`
Input: `data/processed/clean.csv`
Output: `data/processed/pairs.csv` with columns `wrong, right, error`

---

## Constants

| Name | Value | Meaning |
|---|---|---|
| `SEED` | 42 | makes the noise reproducible |
| `NONE_RATE` | 0.15 | 15% of rows are left unchanged (`error = "none"`) so the model learns *not* to change correct sentences |
| `AGREEMENT_SWAPS` | is↔are, was↔were, has↔have, does↔do | verb swaps for agreement errors |
| `ARTICLES` | a, an, the | words that can be dropped |
| `WORD_RE` | `[A-Za-z']+` | a "plain word" (no attached punctuation) |

## Helper: `_match_case(original, replacement)`
If `original` starts uppercase, capitalise `replacement` too (`Is` → `Are`).

## Error functions

Each takes `words` (list from `sentence.split()`) and `rng` (a `random.Random`), and
returns a **new list** or `None` if the error can't be applied.

### `agreement(words, rng)`
Pick a random word in `AGREEMENT_SWAPS`, swap it.
`She is happy.` → `She are happy.`

### `drop_article(words, rng)`
Pick a random `a/an/the` that is **not** the last word, remove it.
If it was the first word, capitalise the new first word.
`The cat sat on the mat.` → `Cat sat on the mat.`

### `repeat_word(words, rng)`
Pick a random plain word (no punctuation attached), insert a copy right after it.
If it was the first word, the copy is lowercased: `The cat` → `The the cat`.
`went to the shop.` → `went to the the shop.`

`ERRORS` maps names to these functions.

## `make_pair(sentence, rng) -> (wrong, error_name)`
1. With probability `NONE_RATE` → `(sentence, "none")`.
2. Otherwise shuffle the error names and try each in turn; the first one that returns a
   changed list wins → `(" ".join(result), name)`.
3. If none apply → `(sentence, "none")`.

Note: rejoining with `" ".join` is safe because `clean()` already collapsed whitespace.

## `build_noise(csv_path, out, seed)`
Reads clean sentences, calls `make_pair` for each, writes `pairs.csv`, and prints a report
of how many rows per error type.

### Ideas for extension
Add more functions to `ERRORS` (e.g. wrong tense, `their/there`, missing comma, swapped
letters). `make_pair` and the report pick them up automatically.
