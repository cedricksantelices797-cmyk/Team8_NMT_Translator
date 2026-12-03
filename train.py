"""Team 8 reconstructed training entry point, not the original historical code.

Defaults to a read-only dataset audit. Training runs write to a NEW output directory.
Historical V4/V5 settings are taken from saved evidence; earlier settings not
recoverable are explicitly marked as assumptions. This script uses a common
PyTorch training loop, not a byte-for-byte recreation of historical notebooks.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import unicodedata
import zipfile

LANG = {"English": "eng_Latn", "Baras": "tgl_Latn", "Caramoran": "tgl_Latn"}
BASE = "facebook/nllb-200-distilled-600M"
V5_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
DIRECTIONS = [a + "_to_" + b for a in LANG for b in LANG if a != b]

def read_csv(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert rows and list(rows[0]) == list(LANG), "Unexpected CSV columns"
    assert all(isinstance(r[l], str) and r[l].strip() for r in rows for l in LANG)
    return rows

def normalize(text):
    return " ".join(re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*",
                               unicodedata.normalize("NFC", text).casefold()))

def audit(train, val, test):
    assert len(train) == 1080 and len(val) == len(test) == 225, "Unexpected split size"
    for rows in (train, val, test):
        keys = [tuple(normalize(r[l]) for l in LANG) for r in rows]
        assert len(set(keys)) == len(keys), "Duplicate aligned rows"
    for l in LANG:
        a, b, c = ({normalize(r[l]) for r in rows} for rows in (train, val, test))
        assert not (a & b or a & c or b & c), f"Cross-split overlap: {l}"
    print("Dataset audit PASSED: 1080 train / 225 validation / 225 test; zero normalized overlap.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direction", choices=DIRECTIONS, required=True)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--data-zip", type=Path)
    inputs.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--mode", choices=["check", "smoke", "train"], default="check")
    p.add_argument("--output", type=Path)
    p.add_argument("--starting-adapter", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--revision")
    p.add_argument("--accept-reconstruction", action="store_true")
    a = p.parse_args()

    train_raw = a.train_csv.read_bytes()
    if a.data_zip:
        with zipfile.ZipFile(a.data_zip) as archive:
            val_raw = archive.read("Team_8_Validation.csv")
            test_raw = archive.read("Team_8_Test.csv")
    else:
        def split_bytes(name):
            matches = list(a.data_dir.rglob(name))
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} in {a.data_dir}")
            return matches[0].read_bytes()
        val_raw = split_bytes("Team_8_Validation.csv")
        test_raw = split_bytes("Team_8_Test.csv")
    train, val, test = map(read_csv, (train_raw, val_raw, test_raw))
    audit(train, val, test)
    source, target = a.direction.split("_to_")
    earlier = source == "English" or a.direction == "Caramoran_to_Baras"
    v3 = a.direction == "Caramoran_to_Baras"
    v5 = target == "English"
    # English-source batch/seed/truncation settings are reconstruction assumptions.
    batch = 2 if earlier else 4
    accum = 4 if earlier else 2
    warmup = .06 if earlier else .10
    max_length = None if a.direction == "Baras_to_Caramoran" else 64
    revision = a.revision or (V5_REVISION if v5 else None)
    assumptions = [
        "Common PyTorch loop; not the original historical training implementation.",
        "Best-loss checkpoint is recorded; historical metric-based checkpoint selection is separate.",
        "Exact reproduction of historical weights is not claimed."
    ]
    if source == "English":
        assumptions.append("Batch size 2, accumulation 4, seed 42, FP16 and max length 64 are reconstruction choices; exact original values or dataset version are not established by the recovered summaries.")
    if v3:
        assumptions.append("Starting adapter identity must be checked by the user; max length 64 and common training loop are reconstruction choices.")
    if a.seed != 42:
        assumptions.append("Seed overridden by user.")
    config = dict(direction=a.direction, base_model=BASE, revision=revision,
                  train_sha256=hashlib.sha256(train_raw).hexdigest(),
                  validation_sha256=hashlib.sha256(val_raw).hexdigest(),
                  train_records=len(train), validation_records=len(val),
                  rank=16, alpha=32, dropout=.05, target_modules=["q_proj","v_proj"],
                  learning_rate=3e-4, weight_decay=.01, optimizer="AdamW",
                  scheduler="linear", warmup_ratio=warmup, epochs=15,
                  batch_size=batch, eval_batch_size=8, gradient_accumulation=accum,
                  seed=a.seed, max_length=max_length,
                  precision="fp16" if earlier else "float32",
                  starting_adapter=str(a.starting_adapter) if a.starting_adapter else None,
                  notes=assumptions)
    print(json.dumps(config, indent=2))
    if a.mode == "check":
        print("CHECK COMPLETED. No models loaded or changed.")
        return
    if not a.accept_reconstruction:
        p.error("Training or smoke test requires --accept-reconstruction.")
    if not a.output or a.output.exists():
        p.error("Supply --output pointing to a NEW directory.")
    if v3 and (not a.starting_adapter or not
               (a.starting_adapter/"adapter_model.safetensors").is_file() or not
               (a.starting_adapter/"adapter_config.json").is_file()):
        p.error("V3 requires the verified or explicitly acknowledged candidate V1 starting adapter.")
    if not v3 and a.starting_adapter:
        p.error("Starting adapter is only supported for the reconstructed V3 path.")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for this training entry point. Use check mode locally.")
    set_seed(a.seed)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(BASE, src_lang=LANG[source], tgt_lang=LANG[target], revision=revision)
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE, revision=revision)
    base.config.use_cache = False
    if v3:
        model = PeftModel.from_pretrained(base, str(a.starting_adapter), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,
            r=16, lora_alpha=32, lora_dropout=.05, target_modules=["q_proj","v_proj"], bias="none"))
    model.to(device)
    params = [v for v in model.parameters() if v.requires_grad]
    assert params and all("lora_" in n for n,v in model.named_parameters() if v.requires_grad)
    epochs = 1 if a.mode == "smoke" else 15
    if a.mode == "smoke":
        train, val = train[:4], val[:4]
    config.update(mode=a.mode, actual_epochs=epochs, actual_train_records=len(train),
                  actual_validation_records=len(val), torch_version=str(torch.__version__))
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/"training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=.01)
    steps_per_epoch = math.ceil(math.ceil(len(train)/batch)/accum)
    # A one-step smoke run with one warmup step would start at zero LR.
    # Disable warmup for the smoke test only and verify actual parameter updates.
    warmup_steps = 0 if a.mode == "smoke" else math.ceil(steps_per_epoch*epochs*warmup)
    sched = get_linear_schedule_with_warmup(opt, warmup_steps, steps_per_epoch*epochs)
    smoke_before = [v.detach().cpu().clone() for v in params] if a.mode == "smoke" else None
    config["actual_warmup_steps"] = warmup_steps
    (a.output/"training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    scaler = torch.amp.GradScaler("cuda", enabled=earlier)
    def encode(rows):
        opts = dict(padding=True, truncation=max_length is not None, return_tensors="pt")
        if max_length is not None:
            opts["max_length"] = max_length
        inputs = tok([r[source].strip() for r in rows], **opts)
        targets = tok(text_target=[r[target].strip() for r in rows], **opts)
        labels = targets["input_ids"].masked_fill(targets["attention_mask"] == 0, -100)
        return {**{k:v.to(device) for k,v in inputs.items()}, "labels":labels.to(device)}
    history = []
    best = (float("inf"), None)
    for epoch in range(1, epochs+1):
        model.train()
        ordered = train.copy()
        random.Random(a.seed+epoch).shuffle(ordered)
        batches = [ordered[i:i+batch] for i in range(0,len(ordered),batch)]
        total = count = 0
        opt.zero_grad(set_to_none=True)
        for i, rows in enumerate(batches):
            inputs = encode(rows)
            n = int((inputs["labels"] != -100).sum())
            group_size = min(accum, len(batches)-(i//accum)*accum)
            with torch.autocast("cuda", dtype=torch.float16, enabled=earlier):
                loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss/group_size).backward()
            total += float(loss.detach())*n
            count += n
            if (i+1)%accum == 0 or i+1 == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if not earlier or scaler.get_scale() >= prev_scale:
                    sched.step()
                opt.zero_grad(set_to_none=True)
        model.eval()
        vt = vc = 0
        with torch.inference_mode():
            for i in range(0,len(val),8):
                inputs = encode(val[i:i+8])
                n = int((inputs["labels"] != -100).sum())
                with torch.autocast("cuda", dtype=torch.float16, enabled=earlier):
                    loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite validation loss")
                vt += float(loss)*n
                vc += n
        rec = dict(epoch=epoch, training_loss=total/count, validation_loss=vt/vc)
        history.append(rec)
        folder = a.output/f"epoch_{epoch:02d}"
        model.save_pretrained(folder, safe_serialization=True)
        tok.save_pretrained(folder)
        if vt/vc < best[0]:
            best = (vt/vc, epoch)
        (a.output/"training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(rec), flush=True)
    if smoke_before is not None:
        assert any(not torch.equal(old, new.detach().cpu()) for old, new in zip(smoke_before, params)), "Smoke test did not update adapter weights"
        print("SMOKE TEST: trainable adapter weights changed.")
    (a.output/"training_summary.json").write_text(json.dumps({
        "best_validation_loss":best[0], "best_loss_epoch":best[1],
        "completed_epochs":epochs, "mode":a.mode,
        "test_set_used_for_training_or_selection":False,
        "historical_weights_reproduced":False}, indent=2), encoding="utf-8")
    print("RUN COMPLETED. Existing deployment unchanged.")

if __name__ == "__main__":
    main()
