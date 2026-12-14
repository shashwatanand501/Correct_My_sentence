import csv
import random
from pathlib import Path

SEED = 42
FIELDNAMES = ["wrong", "right", "error"]


def build_split(
    csv_path="data/processed/pairs.csv",
    out_dir="data/processed/splits",
    seed=SEED,
):
    """Shuffle pairs.csv and cut it into train (90%) / val (5%) / test (5%).

    Each sentence produces exactly one row in pairs.csv, so splitting rows is
    the same as splitting sentences: no sentence can leak from train into test.
    """
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(seed)
    rng.shuffle(rows)

    n = len(rows)
    train_end = int(0.90 * n)
    val_end = int(0.95 * n)

    splits = {
        "train": rows[:train_end],
        "val": rows[train_end:val_end],
        "test": rows[val_end:],
    }

    print("\n============== SPLIT REPORT ==============")
    print(f"Total rows : {n:,}")
    for name, split_rows in splits.items():
        path = out_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(split_rows)

        none_count = sum(r["error"] == "none" for r in split_rows)
        pct = 100 * none_count / max(len(split_rows), 1)
        print(
            f"  {name:5}  {len(split_rows):>7,} rows   "
            f"none: {none_count:>6,} ({pct:.1f}%)   -> {path}"
        )
    print("==========================================")


if __name__ == "__main__":
    build_split()
