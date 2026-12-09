
import csv
from collections import defaultdict

from evaluation.action_classifier import RedActionClassifier


def main():
    stats = defaultdict(
        lambda: {
            "total": 0,
            "SUCCESS": 0,
            "FAILURE": 0
        }
    )

    with open(
        "evaluation/ground_truth.csv",
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    for record in rows:
        category = RedActionClassifier.classify(
            record["action"]
        )

        outcome = record["outcome"]

        stats[category]["total"] += 1

        if outcome in ("SUCCESS", "FAILURE"):
            stats[category][outcome] += 1

    print("\nCATEGORY | TOTAL | SUCCESS | FAILURE")
    print("-" * 55)

    for category, values in sorted(stats.items()):
        print(
            f"{category} | "
            f"{values['total']} | "
            f"{values['SUCCESS']} | "
            f"{values['FAILURE']}"
        )

    print("\nTOTAL RECORDS:", len(rows))


if __name__ == "__main__":
    main()
