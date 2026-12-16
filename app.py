import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel

APP_NAME = "AAGYA Vocal Intelligence"
MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))

raw_origins = os.getenv("CORS_ORIGINS", "*")
origins = ["*"] if raw_origins.strip() == "*" else [
    item.strip() for item in raw_origins.split(",") if item.strip()
]

app = FastAPI(
    title=APP_NAME,
    version="0.1.0",
    description="Self-hosted multilingual lyric transcription API for AAGYA Reel Studio."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_model: Optional[WhisperModel] = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(
            MODEL_NAME,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
        )
    return _model


@app.get("/")
def root():
    return {
        "name": APP_NAME,
        "version": "0.1.0",
        "status": "online",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    # Deliberately does not load the speech model; this makes the health check fast.
    return {
        "ok": True,
        "service": APP_NAME,
        "version": "0.1.0",
        "model": MODEL_NAME,
        "device": DEVICE,
        "model_loaded": _model is not None,
    }


@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: str = Form("auto"),
):
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio filename was provided.")

    allowed = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".webm", ".mp4"}
    suffix = Path(audio.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio format. Use WAV, MP3, M4A, AAC, OGG or FLAC."
        )

    content = await audio.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Audio is too large. Maximum upload size is {MAX_UPLOAD_MB} MB."
        )

    lang = language.strip().lower()
    if lang in ("", "auto", "detect"):
        lang = None
    elif lang not in {"ne", "hi", "en"}:
        raise HTTPException(status_code=400, detail="Language must be auto, ne, hi or en.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        model = get_model()
        segments_iter, info = model.transcribe(
            tmp_path,
            language=lang,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            condition_on_previous_text=True,
        )

        segments = []
        all_words = []

        for segment in segments_iter:
            segment_words = []
            for word in (segment.words or []):
                item = {
                    "text": word.word.strip(),
                    "start": round(float(word.start), 3),
                    "end": round(float(word.end), 3),
                    "probability": round(float(word.probability), 4)
                    if word.probability is not None else None,
                }
                segment_words.append(item)
                all_words.append(item)

            segments.append({
                "text": segment.text.strip(),
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "words": segment_words,
            })

        duration = float(getattr(info, "duration", 0.0) or 0.0)
        detected_language = getattr(info, "language", None) or lang or "unknown"

        return {
            "language": detected_language,
            "duration": round(duration, 3),
            "words": all_words,
            "segments": segments,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"AAGYA recognition failed: {type(exc).__name__}: {str(exc)[:300]}"
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        await audio.close()
