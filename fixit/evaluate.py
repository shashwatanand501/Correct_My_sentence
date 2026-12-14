import csv
from collections import Counter
from pathlib import Path


def load_rows(path):
    """Read a split CSV into a list of dicts: {'wrong', 'right', 'error'}."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate(correct_fn, rows):
    """Run correct_fn on every row and score it."""
    correct = Counter()      # right answers per error type
    total = Counter()        # rows per error type
    none_rows = 0            # how many sentences were already correct
    changed_none = 0         # how many of those the model changed (bad!)

    for row in rows:
        pred = correct_fn(row["wrong"])
        err = row["error"]

        total[err] += 1
        if pred == row["right"]:
            correct[err] += 1

        if err == "none":
            none_rows += 1
            if pred != row["wrong"]:
                changed_none += 1

    return {
        "overall": sum(correct.values()) / max(len(rows), 1),
        "by_error": {e: correct[e] / total[e] for e in total},
        "false_change": changed_none / max(none_rows, 1),
    }


def print_report(name, result):
    print(f"\n=== {name} ===")
    print(f"overall       {result['overall']:6.1%}")
    print(f"false_change  {result['false_change']:6.1%}")
    for err, acc in sorted(result["by_error"].items()):
        print(f"  {err:13} {acc:6.1%}")