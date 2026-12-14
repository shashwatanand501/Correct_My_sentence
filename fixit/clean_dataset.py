import re
import csv
from pathlib import Path
from collections import Counter, defaultdict


def clean(s):
    if not isinstance(s, str):
        return ""

    s = s.replace("\u2018", "'").replace("\u2019", "'")

    # Normalize curly double quotes
    s = s.replace("\u201c", '"').replace("\u201d", '"')

    # Remove unnecessary whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_good(s):
    if not s:
        return False
    if len(s) > 120:
        return False

    words = s.split()

    if not 5 <= len(words) <= 25:
        return False

    if not s[0].isupper():
        return False
    if s[-1] not in ".!?":
        return False

    allowed_punctuation = set(" ,;'- .!?")

    for char in s:
        if not char.isalpha() and char not in allowed_punctuation:
            return False

    for word in words:
        letters = [c for c in word if c.isalpha()]

        if len(letters) > 1 and all(c.isupper() for c in letters):
            return False
    if re.search(r"[A-Za-z]-\s+[a-z]", s):
        return False

    return True


def build_clean(csv_path="res/big_sentences.csv", out="data/clean.txt", big_txt=None):
    csv_path = Path(csv_path)
    out = Path(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    cleaned_sentences = []

    total_rows = 0
    good_count = 0

    pdf_stats = defaultdict(lambda: {"total": 0, "kept": 0})
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            total_rows += 1
            pdf_name = row.get("pdf_file", "Unknown PDF")

            pdf_stats[pdf_name]["total"] += 1

            sentence = clean(row.get("sentence", ""))

            if not is_good(sentence):
                continue

            good_count += 1

            duplicate_key = sentence.casefold()
            if duplicate_key in seen:
                continue
            seen.add(duplicate_key)
            cleaned_sentences.append(sentence)
            pdf_stats[pdf_name]["kept"] += 1

    # Write a proper CSV (header + quoting) so commas inside sentences
    # don't get split into extra columns when read back.
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sentence"])
        for sentence in cleaned_sentences:
            writer.writerow([sentence])

    print(
        f"rows: {total_rows:,} → good: {good_count:,} → unique: {len(cleaned_sentences):,}"
    )
    for name, st in pdf_stats.items():
        pct = 100 * st["kept"] / max(st["total"], 1)
        print(
            f"  {name[:35]:35}  kept {st['kept']:,} of {st['total']:,}  ({pct:.0f}%)"
        )
    print(f"saved: {out}")


if __name__ == "__main__":
    build_clean(
        csv_path="data/interim/big_sentences.csv", out="data/processed/clean.csv"
    )
