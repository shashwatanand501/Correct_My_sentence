import csv
import random
import re
from collections import Counter
from pathlib import Path

SEED = 42
NONE_RATE = 0.15  # share of rows left unchanged (wrong == right)

# Verb forms swapped to create subject-verb agreement errors.
AGREEMENT_SWAPS = {
    "is": "are", "are": "is",
    "was": "were", "were": "was",
    "has": "have", "have": "has",
    "does": "do", "do": "does",
}
ARTICLES = {"a", "an", "the"}
WORD_RE = re.compile(r"[A-Za-z']+")


def _match_case(original, replacement):
    """Give `replacement` the same capitalisation as `original`."""
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def agreement(words, rng):
    """Swap one verb form, e.g. 'She is happy' -> 'She are happy'."""
    candidates = [i for i, w in enumerate(words) if w.lower() in AGREEMENT_SWAPS]
    if not candidates:
        return None
    i = rng.choice(candidates)
    out = words.copy()
    out[i] = _match_case(words[i], AGREEMENT_SWAPS[words[i].lower()])
    return out


def drop_article(words, rng):
    """Remove one 'a' / 'an' / 'the'."""
    candidates = [i for i, w in enumerate(words) if w.lower() in ARTICLES]
    # Need at least one word left after the article.
    candidates = [i for i in candidates if i + 1 < len(words)]
    if not candidates:
        return None
    i = rng.choice(candidates)
    out = words.copy()
    out.pop(i)
    # If the sentence started with the article, capitalise the new first word
    # so the only error is the missing article.
    if i == 0:
        out[0] = out[0][:1].upper() + out[0][1:]
    return out


def repeat_word(words, rng):
    """Repeat one plain word, e.g. 'went to the shop' -> 'went to the the shop'."""
    candidates = [i for i, w in enumerate(words) if WORD_RE.fullmatch(w)]
    if not candidates:
        return None
    i = rng.choice(candidates)
    out = words.copy()
    out.insert(i + 1, words[i].lower() if i == 0 else words[i])
    return out


ERRORS = {
    "agreement": agreement,
    "drop_article": drop_article,
    "repeat_word": repeat_word,
}


def make_pair(sentence, rng):
    """Return (wrong, error) for a correct sentence."""
    if rng.random() < NONE_RATE:
        return sentence, "none"

    words = sentence.split()

    # Try error types in random order; use the first one that applies.
    names = list(ERRORS)
    rng.shuffle(names)
    for name in names:
        result = ERRORS[name](words, rng)
        if result is not None and result != words:
            return " ".join(result), name

    # Nothing could be applied (very rare): keep it unchanged.
    return sentence, "none"


def build_noise(
    csv_path="data/processed/clean.csv",
    out="data/processed/pairs.csv",
    seed=SEED,
):
    csv_path = Path(csv_path)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    counts = Counter()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as input_file, \
            out.open("w", encoding="utf-8-sig", newline="") as output_file:

        reader = csv.DictReader(input_file)
        writer = csv.DictWriter(output_file, fieldnames=["wrong", "right", "error"])
        writer.writeheader()

        for row in reader:
            right = row["sentence"]
            wrong, error = make_pair(right, rng)
            writer.writerow({"wrong": wrong, "right": right, "error": error})
            counts[error] += 1

    total = sum(counts.values())
    print("\n========== NOISE GENERATION REPORT ==========")
    print(f"Total rows : {total:,}")
    for name in ["none", *ERRORS]:
        n = counts[name]
        print(f"  {name:13} {n:>7,}  ({100 * n / max(total, 1):.1f}%)")
    print(f"Output     : {out}")
    print("=============================================")


if __name__ == "__main__":
    build_noise()
