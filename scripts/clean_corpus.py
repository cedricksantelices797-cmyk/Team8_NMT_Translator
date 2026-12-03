"""
Team 8 English-Baras-Caramoran NMT.

Reconstructed corpus cleaning and validation script.
This is not the original historical preprocessing code.

By default, existing corpus files are audited, not overwritten.
"""

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LANGUAGES = ["English", "Baras", "Caramoran"]

EXPECTED = {
    "Team_8_datasets.csv": 1500,
    "Team_8_Final_Master.csv": 1500,
    "Team_8_Train.csv": 1050,
    "Team_8_Validation.csv": 225,
    "Team_8_Test.csv": 225,
    "Team_8_Train_Augmented_V3.csv": 1080,
    "Team_8_Train_Augmented_V4.csv": 1080,
}


def load_dataset(name):
    matches = list(DATA.rglob(name))

    if len(matches) != 1:
        raise ValueError(f"Expected one file: {name}")

    with matches[0].open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not set(LANGUAGES).issubset(
            reader.fieldnames or []
        ):
            raise ValueError(f"Invalid columns: {name}")

        return [
            {lang: row.get(lang) or "" for lang in LANGUAGES}
            for row in reader
        ]


def remove_invalid(text):
    # Remove HTML tags and control characters.
    text = re.sub(r"<[^<>]+>", "", text)

    return "".join(
        char if unicodedata.category(char) != "Cc"
        else " "
        for char in text
    )


def normalize_unicode(text):
    # Preserve accented letters and dialect-specific spelling.
    return unicodedata.normalize("NFC", text)


def normalize_spacing(text):
    return " ".join(text.split())


def comparison_key(text):
    # Case-insensitive keys for duplicate and leakage checks.
    return " ".join(
        unicodedata.normalize("NFKC", text)
        .casefold().split()
    )


def row_key(row):
    return tuple(
        comparison_key(row[lang])
        for lang in LANGUAGES
    )


def clean_corpus(rows):
    current = [row.copy() for row in rows]
    history = []

    stages = [
        ("HTML and control characters", remove_invalid),
        ("Unicode normalization", normalize_unicode),
        ("Whitespace normalization", normalize_spacing),
    ]

    for name, function in stages:
        before = len(current)
        changed = 0

        for row in current:
            for lang in LANGUAGES:
                old = row[lang]
                row[lang] = function(old)
                changed += int(old != row[lang])

        history.append({
            "step": name,
            "rows_before": before,
            "rows_after": len(current),
            "changed_cells": changed,
        })

    before = len(current)

    current = [
        row for row in current
        if all(row[lang].strip() for lang in LANGUAGES)
    ]

    history.append({
        "step": "Missing or empty translations",
        "rows_before": before,
        "rows_after": len(current),
    })

    before = len(current)
    seen = set()
    unique = []

    for row in current:
        key = row_key(row)

        if key not in seen:
            unique.append(row)
            seen.add(key)

    history.append({
        "step": "Duplicate aligned records",
        "rows_before": before,
        "rows_after": len(unique),
    })

    return unique, history


def audit_dataset(rows):
    keys = [row_key(row) for row in rows]

    return {
        "rows": len(rows),
        "missing_or_empty_cells": sum(
            not row[lang].strip()
            for row in rows
            for lang in LANGUAGES
        ),
        "duplicate_aligned_records":
            len(keys) - len(set(keys)),
    }


def check_overlap(datasets):
    results = {}

    for training in [
        "Team_8_Train.csv",
        "Team_8_Train_Augmented_V3.csv",
        "Team_8_Train_Augmented_V4.csv",
    ]:
        splits = {
            "train": datasets[training],
            "validation": datasets["Team_8_Validation.csv"],
            "test": datasets["Team_8_Test.csv"],
        }

        results[training] = {}

        for first, second in combinations(splits, 2):
            pair = f"{first}-{second}"
            results[training][pair] = {}

            for lang in LANGUAGES:
                a = {
                    comparison_key(row[lang])
                    for row in splits[first]
                }

                b = {
                    comparison_key(row[lang])
                    for row in splits[second]
                }

                results[training][pair][lang] = len(a & b)

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--export-cleaned",
        type=Path,
        help="Optional new CSV for cleaned candidate corpus.",
    )

    args = parser.parse_args()

    datasets = {}
    audits = {}

    print("=== FINAL DATASET AUDIT ===")

    for name, expected in EXPECTED.items():
        rows = load_dataset(name)
        datasets[name] = rows

        audit = audit_dataset(rows)
        audit["expected_rows"] = expected
        audit["row_count_matches"] = len(rows) == expected

        audits[name] = audit

        print(
            name,
            "| Rows:", audit["rows"],
            "| Empty:", audit["missing_or_empty_cells"],
            "| Duplicates:", audit["duplicate_aligned_records"],
        )

    print("\n=== CLEANING DRY RUN ===")

    cleaned, history = clean_corpus(
        datasets["Team_8_datasets.csv"]
    )

    for item in history:
        print(item)

    print("\n=== CROSS-SPLIT LEAKAGE CHECK ===")

    overlaps = check_overlap(datasets)

    for training, pairs in overlaps.items():
        print("\nTraining dataset:", training)

        for pair, counts in pairs.items():
            print(pair, counts)

    passed = all(
        item["row_count_matches"]
        and item["missing_or_empty_cells"] == 0
        and item["duplicate_aligned_records"] == 0
        for item in audits.values()
    ) and all(
        count == 0
        for pairs in overlaps.values()
        for languages in pairs.values()
        for count in languages.values()
    )

    report = {
        "provenance": "Reconstructed preprocessing script",
        "historical_cleaning_counts_verified": False,
        "dataset_audits": audits,
        "current_corpus_cleaning_dry_run": history,
        "normalized_split_overlap": overlaps,
        "manual_spelling_changes_applied": False,
        "original_datasets_modified": False,
        "audit_passed": passed,
    }

    output = ROOT / "results" / "Preprocessing_Audit.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.export_cleaned:
        with args.export_cleaned.open(
            "x", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=LANGUAGES
            )
            writer.writeheader()
            writer.writerows(cleaned)

    print("\nAudit report:", output)
    print("Audit passed:", passed)
    print("Original datasets modified: NO")
    print("Model training performed: NO")

    print("\n=== PREPROCESSING AUDIT COMPLETED ===")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
