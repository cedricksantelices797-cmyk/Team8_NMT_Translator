# Historical hybrid engine and reconstructed INT8 conversion

The December 3, 2026 evaluation used PyTorch LoRA for English-to-Baras and English-to-Caramoran and CTranslate2 INT8 for Baras-to-English (V5), Caramoran-to-English (V5), Baras-to-Caramoran (V4 epoch 13), and Caramoran-to-Baras (V3). Six converted models were retained locally, but only four were selected for the final hybrid deployment. The two English-source conversions are not needed.

Recovered configuration: NLLB base revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`, CTranslate2 4.9.1, quantization `int8`, two CPU threads, beam size 4. The original manifests show five individual matching predictions for the remaining-model conversion stage; the original Baras-to-English experiment was marked validation completed. The manifests predate final deployment. They do not prove bitwise identity of a new conversion or establish that all settings of the historical merge operation were recovered.

The actual evaluated INT8 models are preserved in the private local backup, not included in the LoRA release. The release contains the six exported adapters. For the original exact models, arrange authorized access to the preserved folders and set `TEAM8_CT2_DIR` to a directory containing the four direction-named subfolders. Otherwise, use the optional reconstructed conversion below. It creates new artifacts without training and does not overwrite any original model. It is not necessary for the default all-PyTorch installation.

## Reconstruct INT8 artifacts (optional; execution validation pending)

Download and extract the adapter archive from https://github.com/cedricksantelices797-cmyk/Team8_NMT_Translator/releases/tag/v1.0.0 into the repository root. Install the compatible Python environment, then run from the repository root:

```sh
python -m pip install -r requirements-int8.txt
python scripts/convert_int8.py --direction all
```

Use `--offline` only when the pinned base snapshot is cached, and `--model-dir` if the adapters are elsewhere. Each conversion loads a fresh float32 base, merges one LoRA adapter, saves a temporary Hugging Face model, and converts it with INT8 quantization. This reconstruction uses the recorded base revision and quantization version; the precise historical merge implementation remains unavailable. Allow sufficient RAM and several GB of temporary disk space. The script refuses existing destination folders. It records hashes of the input adapter and new converted weight file. A failed or interrupted run may leave a partial output; inspect it or choose a new output directory rather than overwriting originals.

Set these environment variables before starting the server:

Bash:
```sh
export TEAM8_CT2_DIR="$PWD/optimization_experiments/rebuilt_int8"
export TEAM8_USE_CT2=1
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

PowerShell:
```powershell
$env:TEAM8_CT2_DIR = "$PWD\optimization_experiments\rebuilt_int8"
$env:TEAM8_USE_CT2 = "1"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Check `GET /` for the expected four INT8 and two PyTorch directions and test actual translation requests. New converted models require verification against original hashes or predictions before claiming equivalence. Archived hybrid scores and latency remain historical measurements of the original evaluated configuration, not of the default all-PyTorch setup or the reconstructed conversion. Timing also depends on hardware and software.

Conversion API references:
- https://huggingface.co/docs/peft/package_reference/peft_model
- https://opennmt.net/CTranslate2/python/ctranslate2.converters.TransformersConverter.html
- https://opennmt.net/CTranslate2/quantization.html
