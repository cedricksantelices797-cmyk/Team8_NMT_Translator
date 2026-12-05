# Team 8: English–Baras–Caramoran NMT Translator

Low-resource neural machine translation using six NLLB-200-distilled-600M LoRA adapters. English uses `eng_Latn`; Baras and Caramoran use `tgl_Latn` as a proxy, not as a dedicated dialect identifier. The selected adapter distinguishes the dialects. This is a research prototype, not a guarantee of accurate translation.

## Setup (verified in Google Colab)

Clone the public repository:

```bash
git clone https://github.com/cedricksantelices797-cmyk/Team8_NMT_Translator.git
cd Team8_NMT_Translator
```

No GitHub authentication is required.

The clean Colab test passed using Python 3.13.16. Python 3.11 and 3.12 remain candidate alternatives. A CUDA-enabled PyTorch environment is required for training. In Colab, choose a GPU runtime and use its compatible PyTorch build. From the repository root:

```sh
python -m pip install -r requirements.txt
python scripts/clean_corpus.py
python train.py --direction Baras_to_English --data-dir data --train-csv data/Team_8_Train_Augmented_V4.csv --mode check
```

The original ZIP option (`--data-zip`) remains supported. If the extracted splits are nested under `data/`, the validation and test files are located recursively; give the actual path to the chosen training CSV. The audit reads held-out text only for leakage checks, not for training or checkpoint selection. Original corpus: 1,500 records; split: 1,050/225/225. V3 and V4 augmented training each contain 1,080 records. V5 models use the V4 training data. `clean_corpus.py` is a reconstructed audit/cleaner, not recovered original cleaning code. By default it does not overwrite corpus CSVs. Its JSON describes the current dry run, not historical cleaning counts.

## Published model files

Obtain the team's six actual exported adapters. Official model release: https://github.com/cedricksantelices797-cmyk/Team8_NMT_Translator/releases/tag/v1.0.0

Download `Team8_Final_NLLB_LoRA_Adapters.zip` and extract it into the repository root. The repository and model release are publicly accessible. No GitHub account or access token is required to download them. Place each adapter's `adapter_config.json` and `adapter_model.safetensors` in the following folders (retain exported tokenizer files if available):

| Direction | Folder under `model/` |
|---|---|
| English → Baras | `nllb_english_to_baras_15ep_adapter` |
| English → Caramoran | `nllb_english_to_caramoran_15ep_adapter` |
| Baras → Caramoran | `nllb_baras_to_caramoran_v4_epoch13_adapter` |
| Caramoran → Baras | `nllb_caramoran_to_baras_adapter` |
| Baras → English | `nllb_baras_to_english_v5_epoch15_adapter` |
| Caramoran → English | `nllb_caramoran_to_english_v5_epoch15_adapter` |

The portable default loads all six trained adapters into one PyTorch base model. The base model is downloaded from Hugging Face on first use, with default revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. This is the preserved deployment cache revision; exact historical revision for every training run is not established. `TEAM8_MODEL_DIR` can point to an alternate adapter directory, `TEAM8_BASE_REVISION` can override the revision, and `TEAM8_OFFLINE=1` requires the model to be cached. Respect model and dataset redistribution terms.

```sh
python nllb_inference.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/app` for the web UI, or `/docs` for the interactive API. The UI uses Bootstrap via CDN. `GET /` reports configured/loaded engines; `/health` only confirms API availability, not loaded weights. The first inference loads models. Translation input is limited to 64 model tokens (including special tokens), without silent truncation. Confidence is the exponentiated native beam score, not calibrated accuracy. Inference timing excludes initial model loading; API request time can include it. Feedback creates a local SQLite database; do not publish its records.

Example request to `POST /api/v1/translate`:

```json
{"source_text":"I will walk.","source_lang":"english","target_lang":"baras"}
```

The response includes `status`, `translated_text`, `confidence_score`, `confidence_method`, `inference_latency_ms`, and `inference_engine`. Use actual test output in the report.

## Optional historical hybrid engine

The archived final evaluation used PyTorch LoRA for English-source directions and CTranslate2 INT8 for four others. To use the same arrangement, install `requirements-int8.txt`, obtain the **actual evaluated converted model directories**, set `TEAM8_CT2_DIR` to their parent (subfolders `baras_to_english`, `caramoran_to_english`, `baras_to_caramoran`, `caramoran_to_baras`), and set `TEAM8_USE_CT2=1` before launching. Without `TEAM8_CT2_DIR`, legacy relative locations under `optimization_experiments/` are still recognized. The CT2 package must be installed normally for the current OS; Windows-specific bundled packages are not included. Missing INT8 files cause an error rather than silently changing engines. The original evaluated INT8 models are preserved locally. An optional reconstructed conversion script is available in [INT8 Reproducibility Instructions](docs/INT8_REPRODUCIBILITY.md). Actual reconstructed conversion testing remains pending. The default all-PyTorch mode is not the same measured configuration, so archived hybrid latency and metrics must not be represented as measurements of this default.

Bash: `export TEAM8_USE_CT2=1`; PowerShell: `$env:TEAM8_USE_CT2="1"`. Set `TEAM8_CT2_DIR` similarly. Keep the server local; it has no production authentication.

## Training reproducibility

`train.py` is reconstructed, not the original historical trainer. It records assumptions, training configuration and validation loss. It does not claim to regenerate identical historical weights. A GPU smoke test uses only four train/four validation examples, one epoch, and a new output directory; the smoke run disables warmup to allow a real optimizer update. It checks that trainable adapter weights changed. Run after dataset checks, on CUDA:

```sh
python train.py --direction Baras_to_English --data-dir data --train-csv data/Team_8_Train_Augmented_V4.csv --mode smoke --accept-reconstruction --output smoke_runs/baras_english
```

Use a new output path for every run. `--mode train` is a separate optional full 15-epoch run, not necessary to recover existing weights. For reconstructed Caramoran-to-Baras V3 training, `--starting-adapter` must point to a verified or explicitly acknowledged candidate V1 adapter. Historical V3/V4/V5 checkpoint selection and training settings must be described using archived evidence, not inferred from this script. The notebook folder contains historical experiments, including mT5; they may rely on Kaggle resources and are not the fresh-clone setup notebook.

## Research scripts and results

- `python scripts/corpus_statistics.py` analyzes the original corpus only.
- `python scripts/vocabulary_comparison.py --reference /path/to/tgl_sentences.tsv.bz2` repeats the reference sampling procedure using the original Tatoeba download. Compare its hash with the archived configuration; a newer download may differ. Check reference attribution and redistribution rights before publishing sample data.
- `python scripts/benchmark_comparison.py --verify-only` checks archived alignment. Omit `--verify-only` to recompute scores from archived predictions, without inference. Requires both original benchmark evidence ZIPs in `results/source_evidence/` and `results/final_evaluation/All_1350_Details.csv`.
- `python scripts/zero_shot_english.py` reruns English-source zero-shot inference; it uses the archived final evaluation details and is not required for the fresh-clone smoke test.
- `python scripts/final_hybrid_evaluation.py` reruns full hybrid evaluation, requiring the actual hybrid engine and archived complete benchmark ZIP. It refuses mismatched engine configuration. Do not rerun unless needed. New results go to `evaluation_results/`, leaving archived `results/` intact.

Archived results include corpus statistics, six loss graphs, final 1,350-case hybrid evaluation, zero-shot/LoRA benchmark, latency per token length and 48 reviewed error cases. Report the 300 ms target shortfall and limitations of historical source recovery. No new evaluation claims are made by this portability patch.

## Verified Google Colab reproducibility

The clean Google Colab test successfully executed repository
commit `f192b24` using Python 3.13.16, PyTorch 2.14.1+cu130,
Transformers 4.57.6, PEFT 0.18.0 and a Tesla T4 GPU.

- Private GitHub repository authentication and fresh clone passed.
- Published release v1.0.0 downloaded successfully.
- All 12 original adapter files passed SHA-256 verification.
- FastAPI application returned HTTP 200 for all six directions.
- All six published adapters loaded on CUDA.
- The reconstructed train.py completed a one-epoch GPU smoke test.
- Four training and four validation samples were used.
- Training loss: 1.6378324031829834.
- Validation loss: 1.7745680809020996.
- LoRA parameter updates and new adapter export were verified.
- Original deployment adapter hashes remained unchanged.
- No test samples were used for training or model selection.

### Reproducibility evidence

- [Executed Colab notebook](notebooks/Team8_Final_Reproducibility_Test.ipynb)
- [Complete execution evidence](results/source_evidence/Team8_Colab_Reproducibility_Evidence.zip)

The original Colab notebook records the authentication process used while the repository was private. The repository is now public, so new users can clone the source code and download the model release without authentication. The historical notebook is preserved unchanged as execution evidence.

Never store credentials in notebook source code or repository files.

### Performance and limitations

The six-direction Colab test used the portable PyTorch LoRA engine.
Four of six requests achieved inference latency below 300 ms.
The mean inference latency of the five subsequent requests was
245.61 ms, while mean total API duration was 249.98 ms.

The first request reported 2794.42 ms inference latency and
35803.82 ms total API duration, including initial preparation.

These six examples do not replace the historical 1350-case CPU
hybrid evaluation or establish general translation accuracy.

Some newer PEFT adapter configuration fields were ignored by the
installed PEFT version. All six adapters nevertheless loaded
successfully and matched the previous local text outputs.

The training smoke test verifies executable training, not exact
reproduction of historical weights. The reconstructed INT8
conversion helper remains execution-untested. The original
evaluated INT8 models are preserved locally.

## Submission status

Source code, datasets, evaluation evidence, six published
LoRA adapters and fresh-clone reproducibility evidence
are available in the public repository.

Public repository access and model download were verified without signing in on December 5, 2026. Final written submission verification remains required. Historical limitations, actual commit dates
and AI assistance must be disclosed accurately.
