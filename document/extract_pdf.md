# `fixit/extract_pdf.py` — PDF → sentences CSV

**Pipeline step 1.** Reads every PDF in a folder, extracts text page by page, splits it into
sentences, and writes them to a CSV.

Run: `python -m fixit.extract_pdf`
Input: `data/raw/pdfs/*.pdf`
Output: `data/interim/big_sentences.csv`
Depends on: `pypdf` (third-party), `re`, `csv`, `pathlib`.

---

## `extract_sentences(text) -> list[str]`

Splits a block of text into sentences using one regex:

```python
pattern = r'.*?[.!?](?:["\'’”)\]]+)?(?=\s|$)'
```

Read it piece by piece:

| Part | Meaning |
|---|---|
| `.*?` | any characters, as few as possible (lazy) |
| `[.!?]` | a sentence-ending mark |
| `(?:["\'’”)\]]+)?` | optionally followed by closing quotes / brackets, e.g. `."` or `!)` |
| `(?=\s\|$)` | must be followed by whitespace or end of text (look-ahead, not consumed) |

Each match is stripped; empty matches are dropped.

Example:
```python
extract_sentences('He said "Hi." Then he left! Why?')
# ['He said "Hi."', 'Then he left!', 'Why?']
```

**Limitations**
- Abbreviations split wrongly: `"Mr. Darcy came."` → `["Mr.", "Darcy came."]`.
  (Those fragments get filtered out later by `clean_dataset.is_good` because they are too short.)
- Text after the last `.!?` on a page (a sentence that continues onto the next page) is lost.

## `pdfs_to_sentence_csv(pdf_folder, out_path)`

1. Finds `*.pdf` in `pdf_folder` (sorted). If none, prints a message and returns.
2. Creates the output folder if needed.
3. For each PDF, for each page:
   - `page.extract_text()` (empty pages skipped)
   - splits into non-empty lines
   - **treats the first line as the page header** (e.g. running title / page number) and
     the remaining lines as the body
   - joins body lines with spaces, collapses whitespace
   - runs `extract_sentences` on the body
   - writes one CSV row per sentence
4. Prints progress per page and a final total.

### Output columns

| Column | Example |
|---|---|
| `pdf_file` | `pride-and-prejudice-jane-austen.pdf` |
| `page_number` | `12` (1-based) |
| `header` | first line of that page |
| `sentence` | the sentence text |

File is written with `utf-8-sig` encoding (UTF-8 with BOM — Excel-friendly).

### Notes / gotchas
- The "first line = header" rule is a heuristic. On pages without a header, the real first
  line of text is dropped.
- Words hyphenated across a line break become `"some- thing"`; `clean_dataset.is_good`
  rejects these via the `[A-Za-z]-\s+[a-z]` check.
- Requires `pypdf` — now listed in `requirements.txt`.
