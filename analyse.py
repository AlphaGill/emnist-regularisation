"""Compare epoch-100 validation performance without using any test labels."""
import csv
from pathlib import Path


def final_rows():
    with Path(__file__).with_name("runs.csv").open() as f:
        return {r["configuration"]: {k: float(v) for k, v in r.items() if k != "configuration"}
                for r in csv.DictReader(f) if r["epoch"] == "100"}


def select(rows):
    candidates = [key for key in rows if not key.startswith("augment_")]
    return max(candidates, key=lambda k: (rows[k]["validation_accuracy"], -rows[k]["validation_ce"]))


if __name__ == "__main__":
    rows = final_rows()
    print("Validation selection:", select(rows))
    for name in sorted(rows, key=lambda k: -rows[k]["validation_accuracy"]):
        row = rows[name]
        gap = row["validation_ce"] - row["train_ce"]
        print(f"{name:35} {row['validation_accuracy']:.2%}  CE gap {gap:.3f}")
