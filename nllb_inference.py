
from pathlib import Path
from functools import lru_cache
from threading import Lock
import time
import math
import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
from peft import PeftModel

BASE_MODEL = "facebook/nllb-200-distilled-600M"

BASE_REVISION = os.getenv("TEAM8_BASE_REVISION", "f8d333a098d19b4fd9a8b18f94170487ad3f821d")
OFFLINE = os.getenv("TEAM8_OFFLINE", "0") == "1"
MODEL_DIR = Path(os.getenv("TEAM8_MODEL_DIR", str(Path(__file__).resolve().parent / "model"))).resolve()

ADAPTERS = {
    ("english", "baras"): {
        "name": "english_to_baras",
        "path": MODEL_DIR / "nllb_english_to_baras_15ep_adapter",
        "source_code": "eng_Latn",
        "target_code": "tgl_Latn"
    },
    ("english", "caramoran"): {
        "name": "english_to_caramoran",
        "path": MODEL_DIR / "nllb_english_to_caramoran_15ep_adapter",
        "source_code": "eng_Latn",
        "target_code": "tgl_Latn"
    },
    ("baras", "caramoran"): {
        "name": "baras_to_caramoran",
        "path": MODEL_DIR / "nllb_baras_to_caramoran_v4_epoch13_adapter",
        "source_code": "tgl_Latn",
        "target_code": "tgl_Latn"
    },
    ("caramoran", "baras"): {
        "name": "caramoran_to_baras",
        "path": MODEL_DIR / "nllb_caramoran_to_baras_adapter",
        "source_code": "tgl_Latn",
        "target_code": "tgl_Latn"
    },

    ("baras", "english"): {
        "name": "baras_to_english",
        "path": MODEL_DIR / "nllb_baras_to_english_v5_epoch15_adapter",
        "source_code": "tgl_Latn",
        "target_code": "eng_Latn"
    },
    ("caramoran", "english"): {
        "name": "caramoran_to_english",
        "path": MODEL_DIR / "nllb_caramoran_to_english_v5_epoch15_adapter",
        "source_code": "tgl_Latn",
        "target_code": "eng_Latn"
    }
}

model_lock = Lock()
model_load_lock = Lock()


def verify_adapters():
    print("TEAM 8 - VERIFY NLLB ADAPTERS")
    print("=" * 60)

    for (source, target), config in ADAPTERS.items():

        folder = config["path"]

        config_file = folder / "adapter_config.json"
        weights_file = folder / "adapter_model.safetensors"

        if not config_file.is_file():
            raise FileNotFoundError(
                f"Missing adapter configuration: {config_file}"
            )

        if not weights_file.is_file():
            raise FileNotFoundError(
                f"Missing adapter weights: {weights_file}"
            )

        print(f"VERIFIED: {source} -> {target}")

    print("\nAll six NLLB adapters verified.")


@lru_cache(maxsize=1)
def _load_nllb_cached():

    verify_adapters()

    print("\nLOADING NLLB BASE MODEL")

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        src_lang="eng_Latn",
        tgt_lang="tgl_Latn",
        revision=BASE_REVISION, local_files_only=OFFLINE
    )

    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        BASE_MODEL,
        low_cpu_mem_usage=True,
        revision=BASE_REVISION, local_files_only=OFFLINE
    )

    first_adapter = ADAPTERS[("english", "baras")]

    model = PeftModel.from_pretrained(
        base_model,
        str(first_adapter["path"]),
        adapter_name=first_adapter["name"],
        is_trainable=False
    )

    for direction, config in ADAPTERS.items():

        if direction == ("english", "baras"):
            continue

        model.load_adapter(
            str(config["path"]),
            adapter_name=config["name"],
            is_trainable=False
        )

    model = model.to(device)
    model.eval()

    print("\nNLLB MODEL READY")
    print("Base model:", BASE_MODEL)
    print("Device:", device)
    print("Loaded adapters:", len(ADAPTERS))

    for source, target in ADAPTERS:
        print(f"  {source} -> {target}")

    return model, tokenizer, device



def load_nllb():
    with model_load_lock:
        return _load_nllb_cached()


load_nllb.cache_info = _load_nllb_cached.cache_info
load_nllb.cache_clear = _load_nllb_cached.cache_clear


MAX_INPUT_TOKENS = 64


class InputTooLongError(ValueError):
    pass


def validate_input_length(token_count):
    if token_count > MAX_INPUT_TOKENS:
        raise InputTooLongError(
            f"Input contains {token_count} model tokens. "
            f"The limit is {MAX_INPUT_TOKENS} tokens including special tokens. "
            "Please translate a shorter passage or split the text into complete sentences."
        )


def beam_score_to_confidence(score):
    """Exponentiated native beam score; not a calibrated correctness probability."""
    score = float(score)
    if not math.isfinite(score) or score > 1e-6:
        raise RuntimeError(f"Invalid native beam score: {score}")
    return round(math.exp(min(0.0, score)), 6)


def translate_nllb(

    text,
    target_lang,
    source_lang="english",
    *,
    return_confidence=False
):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Translation text cannot be empty.")

    source_lang = source_lang.strip().lower()
    target_lang = target_lang.strip().lower()

    direction = (source_lang, target_lang)

    if direction not in ADAPTERS:
        raise ValueError(
            f"Unsupported NLLB translation direction: "
            f"{source_lang} -> {target_lang}"
        )

    config = ADAPTERS[direction]

    model, tokenizer, device = load_nllb()

    with model_lock:

        start_time = time.perf_counter()

        model.set_adapter(config["name"])

        tokenizer.src_lang = config["source_code"]
        tokenizer.tgt_lang = config["target_code"]

        target_id = tokenizer.convert_tokens_to_ids(
            config["target_code"]
        )

        if target_id == tokenizer.unk_token_id:
            raise ValueError(
                "Invalid NLLB target language token."
            )

        inputs = tokenizer(
            text.strip(),
            return_tensors="pt",
            truncation=False
        )
        validate_input_length(inputs["input_ids"].shape[-1])
        inputs = inputs.to(device)

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_new_tokens=64,
                num_beams=4,
                do_sample=False,
                repetition_penalty=(1.05 if source_lang != "english" else 1.2),
                no_repeat_ngram_size=(0 if source_lang != "english" else 3),
                early_stopping=True,
                return_dict_in_generate=return_confidence,
                output_scores=return_confidence
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        sequence = outputs.sequences[0] if return_confidence else outputs[0]
        confidence = None
        if return_confidence:
            scores = outputs.sequences_scores
            if scores is None or scores.numel() != 1:
                raise RuntimeError("Expected one PyTorch beam score.")
            confidence = beam_score_to_confidence(scores[0].item())

        prediction = tokenizer.decode(
            sequence,
            skip_special_tokens=True
        ).strip()

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

    if return_confidence:
        return prediction, latency_ms, confidence
    return prediction, latency_ms


if __name__ == "__main__":

    verify_adapters()

    print("\nSUPPORTED NLLB DIRECTIONS")
    print("=" * 60)

    for source, target in ADAPTERS:
        print(f"{source} -> {target}")

    print("\nMODEL FILE VERIFICATION COMPLETE")
    print("No inference executed.")
    print("No model download started.")
