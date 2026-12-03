
import time
import sqlite3
from pathlib import Path
from typing import Literal


from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field


from nllb_inference import InputTooLongError
from hybrid_inference import (
    translate_hybrid, get_engine_status, configured_engines
)


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "feedback.db"

app = FastAPI(
    title="Team 8 NMT Translator",
    description="English, Baras, and Caramoran Neural Machine Translation",
    version="2.0.0"
)

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


SUPPORTED_DIRECTIONS = {
    ("english", "baras"),
    ("english", "caramoran"),
    ("baras", "english"),
    ("caramoran", "english"),
    ("baras", "caramoran"),
    ("caramoran", "baras")
}


class TranslationRequest(BaseModel):
    source_text: str = Field(
        min_length=1,
        max_length=1000
    )

    source_lang: Literal[
        "english",
        "baras",
        "caramoran"
    ]

    target_lang: Literal[
        "eng_Latn",
        "english",
        "baras",
        "caramoran"
    ]


class FeedbackRequest(BaseModel):
    source_text: str = Field(
        min_length=1,
        max_length=1000
    )

    source_lang: Literal[
        "english",
        "baras",
        "caramoran"
    ]

    target_lang: Literal[
        "eng_Latn",
        "english",
        "baras",
        "caramoran"
    ]

    translated_text: str = Field(
        min_length=1
    )


@app.get("/")
def home():

    engines = get_engine_status()
    ready = set(engines["ready_directions"])
    nllb_loaded = engines["pytorch_loaded"]

    mt5_loaded = False  # Historical mT5 experiment is not a deployed engine.

    return {
        "project": "Team 8 NMT Translator",
        "status": "running",
        "version": "2.0.0",
        "supported_translation_directions": 6,
        "model_loaded": {
            "dialect_to_english": bool(
                ready & {"baras_to_english", "caramoran_to_english"}
            ),
            "mt5_backup": mt5_loaded,
            "english_to_dialect": bool(
                ready & {"english_to_baras", "english_to_caramoran"}
            ),
            "direct_dialect": bool(
                ready & {"baras_to_caramoran", "caramoran_to_baras"}
            ),
            "nllb": nllb_loaded or bool(engines["ct2_cached"]),
            "pytorch_nllb": nllb_loaded
        },
        "inference_engines": engines
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "api": "FastAPI"
    }


@app.get("/api/v1/languages")
def languages():

    return {
        "languages": [
            "english",
            "baras",
            "caramoran"
        ],
        "supported_directions": [
            "English to Baras",
            "English to Caramoran",
            "Baras to English",
            "Caramoran to English",
            "Baras to Caramoran",
            "Caramoran to Baras"
        ],
        "inference_engines": configured_engines(),
        "models": {
            "english_to_baras": "NLLB-200 LoRA 15 epochs",
            "english_to_caramoran": "NLLB-200 LoRA 15 epochs",
            "baras_to_english": "NLLB-200 LoRA V5 Epoch 15",
            "caramoran_to_english": "NLLB-200 LoRA V5 Epoch 15",
            "baras_to_caramoran": "NLLB-200 LoRA V4 Epoch 13",
            "caramoran_to_baras": "NLLB-200 LoRA V3 Epoch 15"
        }
    }


@app.post("/api/v1/translate")
def translate(request: TranslationRequest):

    text = request.source_text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Source text cannot be empty."
        )

    source = request.source_lang.lower()
    target = request.target_lang

    if target in ["eng_Latn", "english"]:
        target = "english"
    else:
        target = target.lower()

    direction = (source, target)

    if direction not in SUPPORTED_DIRECTIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Translation direction not supported: "
                f"{source} to {target}"
            )
        )

    print("\n[TEAM 8] TRANSLATION REQUEST")
    print("[TEAM 8] Direction:", source, "->", target)

    try:

        prediction, latency_ms, engine, confidence = translate_hybrid(
            text=text,
            source_lang=source,
            target_lang=target,
            return_confidence=True
        )

        print("[TEAM 8] Selected engine:", engine)

        print("[TEAM 8] Translation completed.")
        print("[TEAM 8] Latency:", latency_ms, "ms")

        return {
            "status": "success",
            "translated_text": prediction,
            "confidence_score": confidence,
            "confidence_method": "exp_native_beam_score_uncalibrated",
            "inference_latency_ms": latency_ms,
            "inference_engine": engine
        }

    except HTTPException:
        raise

    except InputTooLongError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except FileNotFoundError as error:

        print("[TEAM 8] Model file missing:", error)

        raise HTTPException(
            status_code=503,
            detail="Required translation model files were not found."
        ) from error

    except Exception as error:

        print("[TEAM 8] Translation error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail=(
                "Translation failed. "
                "Check the server terminal for details."
            )
        ) from error


@app.post("/api/v1/feedback")
def report_inaccurate_translation(
    feedback: FeedbackRequest
):

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10
    )

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS translation_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor = connection.execute("""
            INSERT INTO translation_feedback (
                source_text,
                source_lang,
                target_lang,
                translated_text
            )
            VALUES (?, ?, ?, ?)
        """, (
            feedback.source_text,
            feedback.source_lang,
            feedback.target_lang,
            feedback.translated_text
        ))

        connection.commit()

        return {
            "status": "success",
            "message": "Inaccurate translation reported successfully.",
            "feedback_id": cursor.lastrowid
        }

    finally:
        connection.close()


@app.get("/app", response_class=HTMLResponse)
def translator_page(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )
