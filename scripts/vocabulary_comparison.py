from pathlib import Path
from collections import Counter
from datetime import datetime
import bz2
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import unicodedata

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--reference", type=Path, required=True, help="Original Tatoeba tgl_sentences.tsv.bz2 archive")
a = p.parse_args()
corpus = root / "data" / "Team_8_datasets.csv"
reference = a.reference
languages = ["English", "Baras", "Caramoran"]
seed = 42

def tokenize(text):
    return re.findall(
        r"[^\W_]+(?:[-'’][^\W_]+)*",
        unicodedata.normalize("NFC", text).casefold(),
        flags=re.UNICODE
    )

with corpus.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 1500, "Expected 1,500 original corpus rows."
assert all(l in rows[0] for l in languages), "Missing language column."
texts = {l: [row[l].strip() for row in rows] for l in languages}
assert all(all(s for s in t) for t in texts.values()), "Empty sentence found."

unique = []
seen = set()
raw_count = 0
with bz2.open(reference, "rt", encoding="utf-8", newline="") as f:
    for row in csv.reader(f, delimiter="\t"):
        raw_count += 1
        assert len(row) == 3 and row[1] == "tgl", "Unexpected reference record."
        sid, lang, sentence = row
        key = " ".join(tokenize(sentence))
        if key and key not in seen:
            seen.add(key)
            unique.append((sid, lang, sentence))

assert len(unique) >= 1500, "Insufficient unique reference records."
sample = random.Random(seed).sample(unique, 1500)
texts["Tagalog"] = [s for _, _, s in sample]

out = root / "evaluation_results" / f"Vocabulary_Comparison_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(parents=True, exist_ok=False)

def save(name, records):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

save("Tagalog_Reference_Sample.csv", [
    {"Sentence_ID": sid, "Language": lang, "Text": s}
    for sid, lang, s in sample
])

summary, distributions, vocab = [], [], {}
for lang, sentences in texts.items():
    tokens = [tokenize(s) for s in sentences]
    lengths = [len(t) for t in tokens]
    counts = Counter(t for sentence in tokens for t in sentence)
    vocab[lang] = set(counts)
    total = sum(counts.values())
    summary.append({
        "Language": lang,
        "Sentences": len(sentences),
        "Total_Tokens": total,
        "Vocabulary_Size": len(counts),
        "TTR": round(len(counts)/total, 6),
        "TTR_Percent": round(100*len(counts)/total, 4),
        "Mean_Length": round(statistics.mean(lengths), 4),
        "Median_Length": statistics.median(lengths),
        "Minimum_Length": min(lengths),
        "Maximum_Length": max(lengths),
        "Standard_Deviation": round(statistics.pstdev(lengths), 4)
    })
    for length, count in sorted(Counter(lengths).items()):
        distributions.append({"Language": lang, "Sentence_Length": length,
                              "Frequency": count, "Percentage": round(100*count/len(sentences),4)})

overlap, shared = [], []
for lang in ["Baras", "Caramoran"]:
    a, b = vocab[lang], vocab["Tagalog"]
    intersection = a & b
    overlap.append({
        "Language": lang,
        "Reference": "Tagalog",
        "Dialect_Vocabulary_Size": len(a),
        "Reference_Vocabulary_Size": len(b),
        "Shared_Word_Types": len(intersection),
        "Vocabulary_Overlap_Percent": round(100*len(intersection)/len(a),4),
        "Jaccard_Percent": round(100*len(intersection)/len(a | b),4)
    })
    shared.extend({"Language": lang, "Shared_Token": t} for t in sorted(intersection))

save("Corpus_Reference_Statistics.csv", summary)
save("Sentence_Length_Distribution.csv", distributions)
save("Vocabulary_Overlap.csv", overlap)
if shared:
    save("Shared_Word_Types.csv", shared)
else:
    (out / "Shared_Word_Types.csv").write_text("Language,Shared_Token\n", encoding="utf-8-sig")

config = {
    "original_corpus": corpus.name,
    "original_corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
    "reference_source": "Tatoeba",
    "reference_url": "https://tatoeba.org/en/downloads",
    "reference_file": reference.name,
    "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
    "reference_raw_rows": raw_count,
    "reference_unique_token_sequences": len(unique),
    "reference_sample_size": len(sample),
    "sampling": "random without replacement, in original file order after deduplication",
    "seed": seed,
    "tokenization": "NFC, casefold, Unicode word-based, internal hyphens and apostrophes retained",
    "deduplication": "first occurrence of each nonempty normalized token sequence",
    "primary_overlap": "shared word types / dialect vocabulary size * 100",
    "jaccard": "shared word types / union of both vocabularies * 100",
    "limitations": "Domain and token counts differ; exact surface-form matches only; no stemming; reference used for analysis only."
}
(out / "Vocabulary_Analysis_Config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

print("=== TAGALOG REFERENCE VERIFICATION ===")
print("Raw rows:", raw_count)
print("Unique normalized sentences:", len(unique))
print("Sample:", len(sample), "| Seed:", seed)
print("\n=== CORPUS STATISTICS ===")
for row in summary:
    print(json.dumps(row, ensure_ascii=False))
print("\n=== VOCABULARY OVERLAP ===")
for row in overlap:
    print(json.dumps(row, ensure_ascii=False))
print("\nOutput folder:", out)
print("VOCABULARY COMPARISON COMPLETED")
