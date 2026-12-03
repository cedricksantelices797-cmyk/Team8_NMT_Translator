"""Reconstruct the four INT8 models used by the historical hybrid engine.
This is a new conversion helper, not the original conversion source code.
No training is performed, and existing outputs are never overwritten.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = ("baras_to_english", "caramoran_to_english",
              "baras_to_caramoran", "caramoran_to_baras")
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=("all", *DIRECTIONS), default="all")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "optimization_experiments" / "rebuilt_int8")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    # Use the same pinned base model and adapter mapping as the application.
    os.environ["TEAM8_MODEL_DIR"] = str(args.model_dir.resolve())
    os.environ["TEAM8_BASE_REVISION"] = REVISION
    os.environ["TEAM8_OFFLINE"] = "1" if args.offline else "0"
    sys.path.insert(0, str(ROOT))
    import torch
    import ctranslate2
    from ctranslate2.converters import TransformersConverter
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from nllb_inference import ADAPTERS, BASE_MODEL

    if ctranslate2.__version__ != "4.9.1":
        raise RuntimeError("Use the recovered CTranslate2 version 4.9.1.")
    torch.set_num_threads(2)
    names = DIRECTIONS if args.direction == "all" else (args.direction,)
    root = args.output.resolve()
    # Reject all existing destinations before starting any conversion.
    for name in names:
        if (root / name).exists():
            raise FileExistsError(f"Existing output: {root / name}")
        config = ADAPTERS[tuple(name.split("_to_"))]
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (config["path"] / filename).is_file():
                raise FileNotFoundError(config["path"] / filename)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"provenance": "reconstructed conversion, not original weights",
                "base_model": BASE_MODEL, "base_revision": REVISION,
                "ctranslate2_version": ctranslate2.__version__,
                "quantization": "int8", "torch_threads": 2, "models": {}}
    for name in names:
        config = ADAPTERS[tuple(name.split("_to_"))]
        start = time.perf_counter()
        print(f"Converting {name}", flush=True)
        # A fresh base for each direction prevents accidental cumulative merging.
        base = AutoModelForSeq2SeqLM.from_pretrained(
            BASE_MODEL, revision=REVISION, local_files_only=args.offline,
            torch_dtype=torch.float32, low_cpu_mem_usage=True)
        model = PeftModel.from_pretrained(base, str(config["path"]), is_trainable=False)
        merged = model.merge_and_unload(safe_merge=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL, revision=REVISION, local_files_only=args.offline,
            src_lang=config["source_code"], tgt_lang=config["target_code"])
        with tempfile.TemporaryDirectory(prefix="team8_merge_", dir=root) as temp:
            merged.save_pretrained(temp, safe_serialization=True)
            tokenizer.save_pretrained(temp)
            del merged, model, base, tokenizer
            gc.collect()
            dest = root / name
            TransformersConverter(temp, low_cpu_mem_usage=True).convert(
                str(dest), quantization="int8", force=False)
        if not ctranslate2.contains_model(str(dest)):
            raise RuntimeError(f"Invalid output model: {name}")
        manifest["models"][name] = {
            "adapter_sha256": sha256(config["path"] / "adapter_model.safetensors"),
            "model_sha256": sha256(dest / "model.bin"),
            "model_size_bytes": (dest / "model.bin").stat().st_size,
            "conversion_seconds": round(time.perf_counter()-start, 2)}
        print("CONVERTED:", name, flush=True)
    report = root / ("reconstruction_" + args.direction + ".json")
    report.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Manifest:", report)
    print("No training performed. Inference and equivalence tests remain separate.")


if __name__ == "__main__":
    main()
