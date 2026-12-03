from collections import OrderedDict
from pathlib import Path
from threading import Lock
import os
import time

from transformers import AutoTokenizer
from nllb_inference import (
    ADAPTERS, BASE_MODEL, BASE_REVISION, OFFLINE, load_nllb, translate_nllb,
    beam_score_to_confidence, validate_input_length, MAX_INPUT_TOKENS
)


PROJECT = Path(__file__).resolve().parent
REVISION = BASE_REVISION
EXPERIMENTS = PROJECT / "optimization_experiments"
REMAINING = EXPERIMENTS / "CT2_Remaining_Models_20261203_121129"

CT2_PATHS = {
    ("baras", "english"): (
        EXPERIMENTS / "CT2_Baras_English_20261203_120007_132484" / "ct2_int8"
    ),
    ("caramoran", "english"): REMAINING / "caramoran_to_english",
    ("baras", "caramoran"): REMAINING / "baras_to_caramoran",
    ("caramoran", "baras"): REMAINING / "caramoran_to_baras",
}

# Fresh installations use the six original LoRA adapters. Opt in to INT8
# only when the four evaluated converted models are available.
if os.getenv("TEAM8_CT2_DIR"):
    CT2_PATHS = {d: Path(os.environ["TEAM8_CT2_DIR"]) / "_to_".join(d)
                 for d in CT2_PATHS}
USE_CT2 = os.environ.get("TEAM8_USE_CT2", "0") == "1"
MAX_CACHED_CT2 = 2
ENGINE_LOCK = Lock()
_ct2_cache = OrderedDict()


def engine_for(direction):
    if USE_CT2 and direction in CT2_PATHS:
        return "CTranslate2_INT8"
    return "PyTorch_LoRA"


def configured_engines():
    return {
        "_to_".join(direction): engine_for(direction)
        for direction in ADAPTERS
    }


def get_engine_status():
    with ENGINE_LOCK:
        pytorch_loaded = load_nllb.cache_info().currsize > 0
        ready = [
            "_to_".join(direction)
            for direction in ADAPTERS
            if (
                direction in _ct2_cache
                if engine_for(direction) == "CTranslate2_INT8"
                else pytorch_loaded
            )
        ]
        return {
            "configured": configured_engines(),
            "pytorch_loaded": pytorch_loaded,
            "ct2_cached": ["_to_".join(d) for d in _ct2_cache],
            "ct2_cache_limit": MAX_CACHED_CT2,
            "ready_directions": ready,
        }


def _get_ct2(direction):
    # Caller holds ENGINE_LOCK: cache changes and inference are serialized.
    if direction in _ct2_cache:
        _ct2_cache.move_to_end(direction)
        return _ct2_cache[direction]

    import ctranslate2

    path = CT2_PATHS[direction]
    if not ctranslate2.contains_model(str(path)):
        raise FileNotFoundError(f"Missing CTranslate2 model: {path}")

    if len(_ct2_cache) >= MAX_CACHED_CT2:
        evicted, _ = _ct2_cache.popitem(last=False)
        del _
        print("[TEAM 8] CT2 cache evicted:", evicted)

    config = ADAPTERS[direction]
    start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        revision=REVISION,
        src_lang=config["source_code"],
        tgt_lang=config["target_code"],
        local_files_only=OFFLINE
    )
    translator = ctranslate2.Translator(
        str(path),
        device="cpu",
        compute_type="int8",
        inter_threads=1,
        intra_threads=2
    )

    _ct2_cache[direction] = (translator, tokenizer)
    print("[TEAM 8] CT2 model loaded:", direction,
          "| Load ms:", round((time.perf_counter() - start) * 1000, 2))
    return translator, tokenizer


def _translate_ct2(text, direction, *, return_confidence=False):
    config = ADAPTERS[direction]
    translator, tokenizer = _get_ct2(direction)

    # Inference timing excludes initial model loading, as in the original engine.
    start = time.perf_counter()
    source_ids = tokenizer.encode(
        text.strip(), add_special_tokens=True,
        truncation=False
    )
    validate_input_length(len(source_ids))
    source_tokens = tokenizer.convert_ids_to_tokens(source_ids)

    result = translator.translate_batch(
        [source_tokens],
        target_prefix=[[config["target_code"]]],
        beam_size=4,
        patience=1,
        length_penalty=1.0,
        repetition_penalty=1.05,
        no_repeat_ngram_size=0,
        max_input_length=MAX_INPUT_TOKENS,
        max_decoding_length=64,
        sampling_topk=1,
        return_scores=return_confidence
    )

    output = result[0].hypotheses[0]
    if not output or output[0] != config["target_code"]:
        raise RuntimeError("Unexpected CT2 target language prefix.")

    prediction = tokenizer.decode(
        tokenizer.convert_tokens_to_ids(output[1:]),
        skip_special_tokens=True
    ).strip()

    if not prediction:
        raise RuntimeError("Empty CTranslate2 translation.")

    confidence = None
    if return_confidence:
        scores = result[0].scores
        if len(scores) != 1:
            raise RuntimeError("Expected one CTranslate2 beam score.")
        confidence = beam_score_to_confidence(scores[0])

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    if return_confidence:
        return prediction, latency_ms, confidence
    return prediction, latency_ms


def translate_hybrid(text, source_lang, target_lang, *, return_confidence=False):
    direction = (source_lang, target_lang)
    if direction not in ADAPTERS:
        raise ValueError(f"Unsupported direction: {direction}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Translation text cannot be empty.")

    engine = engine_for(direction)

    # Single-user laptop: prevent simultaneous CPU-heavy model operations.
    with ENGINE_LOCK:
        if engine == "CTranslate2_INT8":
            result = _translate_ct2(
                text, direction, return_confidence=return_confidence
            )
        else:
            result = translate_nllb(
                text=text,
                source_lang=source_lang,
                target_lang=target_lang,
                return_confidence=return_confidence
            )
    if return_confidence:
        prediction, latency_ms, confidence = result
        return prediction, latency_ms, engine, confidence
    prediction, latency_ms = result
    return prediction, latency_ms, engine
