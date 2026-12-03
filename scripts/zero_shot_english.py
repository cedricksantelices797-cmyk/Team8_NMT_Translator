from pathlib import Path
from datetime import datetime
import csv
import json
import torch
import sacrebleu
import transformers

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu.metrics import BLEU, CHRF, TER

BASE_MODEL = "facebook/nllb-200-distilled-600M"

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "results"
    / "final_evaluation"
    / "All_1350_Details.csv"
)

OUTPUT_DIR = (
    ROOT / "evaluation_results"
    / f"ZeroShot_English_Directions_{datetime.now():%Y%m%d_%H%M%S}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

print("=" * 65)
print("TEAM 8 - FINAL ZERO-SHOT BASELINE EVALUATION")
print("=" * 65)

with INPUT_FILE.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

baras = sorted(
    [r for r in rows if r["Direction"] == "english_to_baras"],
    key=lambda r: int(r["Index"])
)

caramoran = sorted(
    [r for r in rows if r["Direction"] == "english_to_caramoran"],
    key=lambda r: int(r["Index"])
)

assert len(baras) == 225
assert len(caramoran) == 225

assert len({r["Index"] for r in baras}) == 225
assert len({r["Index"] for r in caramoran}) == 225

assert [r["Index"] for r in baras] == [
    r["Index"] for r in caramoran
], "Test indices do not match."

assert [r["Source"] for r in baras] == [
    r["Source"] for r in caramoran
], "English test inputs do not match."

print("Test dataset verified: 225 aligned English inputs")
print("Baras references: 225")
print("Caramoran references: 225")
print("Model:", BASE_MODEL)
print("Device: CPU")
print("LoRA adapters: NOT LOADED")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    src_lang="eng_Latn",
    tgt_lang="tgl_Latn"
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    low_cpu_mem_usage=True
)

model.eval()

target_id = tokenizer.convert_tokens_to_ids("tgl_Latn")

assert target_id != tokenizer.unk_token_id

predictions = []

raw_file = OUTPUT_DIR / "Raw_ZeroShot_Predictions.csv"

with raw_file.open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["Index", "Source", "Prediction"]
    )

    writer.writeheader()

    with torch.inference_mode():

        for i, row in enumerate(baras, start=1):

            inputs = tokenizer(
                row["Source"].strip(),
                return_tensors="pt",
                truncation=False
            )

            output = model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_new_tokens=64,
                num_beams=4,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                early_stopping=True
            )

            prediction = tokenizer.decode(
                output[0],
                skip_special_tokens=True
            ).strip()

            predictions.append(prediction)

            writer.writerow({
                "Index": row["Index"],
                "Source": row["Source"],
                "Prediction": prediction
            })

            f.flush()

            if i == 1 or i % 10 == 0 or i == 225:
                print(
                    f"Zero-shot inference: {i}/225",
                    flush=True
                )

bleu = BLEU()
chrf = CHRF(word_order=2)
ter = TER()

summary = []

for direction, test_rows in [
    ("english_to_baras", baras),
    ("english_to_caramoran", caramoran)
]:

    references = [r["Reference"] for r in test_rows]

    detail_file = OUTPUT_DIR / f"ZeroShot_{direction}.csv"

    with detail_file.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Direction",
                "Index",
                "Source",
                "Reference",
                "Prediction"
            ]
        )

        writer.writeheader()

        for row, prediction in zip(test_rows, predictions):
            writer.writerow({
                "Direction": direction,
                "Index": row["Index"],
                "Source": row["Source"],
                "Reference": row["Reference"],
                "Prediction": prediction
            })

    result = {
        "Direction": direction,
        "Model": "NLLB Zero-Shot",
        "Samples": len(predictions),
        "BLEU": round(
            bleu.corpus_score(predictions, [references]).score, 4
        ),
        "chrF++": round(
            chrf.corpus_score(predictions, [references]).score, 4
        ),
        "TER": round(
            ter.corpus_score(predictions, [references]).score, 4
        )
    }

    summary.append(result)

summary_file = OUTPUT_DIR / "ZeroShot_Metrics_Summary.csv"

with summary_file.open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

metadata = {
    "base_model": BASE_MODEL,
    "source_code": "eng_Latn",
    "target_proxy_code": "tgl_Latn",
    "lora_loaded": False,
    "device": "cpu",
    "unique_inferences": 225,
    "evaluated_direction_predictions": 450,
    "num_beams": 4,
    "max_new_tokens": 64,
    "do_sample": False,
    "repetition_penalty": 1.2,
    "no_repeat_ngram_size": 3,
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "sacrebleu_version": sacrebleu.__version__,
    "metric_signatures": {
        "BLEU": str(bleu.get_signature()),
        "chrF++": str(chrf.get_signature()),
        "TER": str(ter.get_signature())
    }
}

with (OUTPUT_DIR / "Evaluation_Config.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\n=== FINAL ZERO-SHOT RESULTS ===")

for result in summary:
    print(json.dumps(result, indent=4))

print("\nUnique model inferences:", len(predictions))
print("Evaluated direction predictions:", len(predictions) * 2)
print("Output folder:", OUTPUT_DIR)
print("ZERO-SHOT EVALUATION COMPLETED")

