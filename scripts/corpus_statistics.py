from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import re
import statistics
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data" / "Team_8_datasets.csv"

output = (
    ROOT
    / "evaluation_results"
    / f"Corpus_Statistics_{datetime.now():%Y%m%d_%H%M%S}"
)

output.mkdir(parents=True, exist_ok=False)

languages = ["English", "Baras", "Caramoran"]

with source.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 1500, "Unexpected corpus size."

assert all(
    language in rows[0] for language in languages
), "Missing language columns."

def tokenize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return re.findall(
        r"[^\W_]+(?:[-'’][^\W_]+)*",
        text,
        flags=re.UNICODE
    )

def save_csv(filename, records):
    with (output / filename).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

summary = []
distributions = []
vocabulary = []

print("=" * 65)
print("TEAM 8 - ORIGINAL CORPUS STATISTICAL ANALYSIS")
print("=" * 65)

print("Original aligned records:", len(rows))
print("Augmented training records: EXCLUDED")
print("Tokenization: Unicode word-based, case-insensitive")

for language in languages:

    sentences = [
        str(row.get(language) or "").strip()
        for row in rows
    ]

    tokenized = [
        tokenize(sentence) for sentence in sentences
    ]

    lengths = [len(tokens) for tokens in tokenized]

    counts = Counter(
        token
        for tokens in tokenized
        for token in tokens
    )

    total_tokens = sum(counts.values())
    unique_tokens = len(counts)

    ttr = (
        unique_tokens / total_tokens
        if total_tokens else 0
    )

    result = {
        "Language": language,
        "Sentences": len(sentences),
        "Empty_Sentences": sum(
            not sentence for sentence in sentences
        ),
        "Total_Tokens": total_tokens,
        "Vocabulary_Size": unique_tokens,
        "TTR": round(ttr, 6),
        "TTR_Percent": round(ttr * 100, 4),
        "Mean_Length": round(
            statistics.mean(lengths), 4
        ),
        "Median_Length": statistics.median(lengths),
        "Minimum_Length": min(lengths),
        "Maximum_Length": max(lengths),
        "Standard_Deviation": round(
            statistics.pstdev(lengths), 4
        )
    }

    summary.append(result)

    print(f"\n=== {language.upper()} ===")

    for key, value in result.items():
        print(f"{key}: {value}")

    for length, frequency in sorted(
        Counter(lengths).items()
    ):
        distributions.append({
            "Language": language,
            "Sentence_Length": length,
            "Frequency": frequency,
            "Percentage": round(
                frequency / len(sentences) * 100, 4
            )
        })

    for word, frequency in counts.most_common():
        vocabulary.append({
            "Language": language,
            "Token": word,
            "Frequency": frequency
        })

save_csv("Corpus_Statistics_Summary.csv", summary)

save_csv(
    "Sentence_Length_Distribution.csv",
    distributions
)

save_csv(
    "Vocabulary_Frequency.csv",
    vocabulary
)

print("\n=== OUTPUT FILES ===")

for file in sorted(output.iterdir()):
    print(file.name)

print("\nOutput folder:", output)

print("ORIGINAL CORPUS ANALYSIS COMPLETED")
