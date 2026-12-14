import re


def identity(s):
    """Do nothing: return the sentence unchanged."""
    return s


def dedupe_words(s):
    """Remove a repeated word: 'the the' -> 'the'."""
    return re.sub(r"\b(\w+) \1\b", r"\1", s, flags=re.IGNORECASE)


if __name__ == "__main__":
    from fixit.evaluate import load_rows, evaluate, print_report

    rows = load_rows("data/processed/splits/val.csv")
    for name, fn in [("identity", identity), ("dedupe_words", dedupe_words)]:
        print_report(name, evaluate(fn, rows))
