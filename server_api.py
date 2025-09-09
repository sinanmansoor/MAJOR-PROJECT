"""
FastAPI backend for the Emotional Assistant

Provides an HTTP API that a Lovable front-end can call.

Endpoints:
- GET /health               -> { status: "ok" }
- POST /api/analyze         -> multipart: audio (WAV 16k mono), image (PNG/JPG), name (opt), api_key (opt)
                               Returns transcript, emotions, reply text, TTS audio (base64), annotated image (base64 PNG).

Run (PowerShell):
    uvicorn server_api:app --host 0.0.0.0 --port 8000

Then from your front-end, POST to http://<HOST>:8000/api/analyze with form-data.
"""
from __future__ import annotations

import base64
import io
import os
import wave
from typing import Optional, Tuple, Any, Dict

import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from gtts import gTTS

from google_ai_client import GoogleAIClient
from stt import transcribe_numpy
from emotion_fusion import EmotionFuser


SAMPLE_RATE = 16000


def _wav_bytes_to_numpy(data: bytes) -> Tuple[np.ndarray, int]:
    """Decode PCM WAV bytes to float32 mono numpy array and return (audio, sr)."""
    try:
        with wave.open(io.BytesIO(data), 'rb') as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            pcm = wf.readframes(n_frames)
        if sampwidth == 2:
            dtype = np.int16
        elif sampwidth == 4:
            dtype = np.int32
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
        audio = np.frombuffer(pcm, dtype=dtype).astype(np.float32)
        if n_channels > 1:
            audio = audio.reshape(-1, n_channels)[:, 0]
        # Normalize to [-1, 1]
        if dtype == np.int16:
            audio /= 32768.0
        elif dtype == np.int32:
            audio /= 2147483648.0
        return audio, framerate
    except Exception as e:
        raise ValueError(f"Invalid WAV data: {e}")


def _resample_to_16k(audio: np.ndarray, sr_in: int) -> np.ndarray:
    if sr_in == SAMPLE_RATE:
        return audio.astype("float32")
    ratio = SAMPLE_RATE / float(sr_in)
    x = np.arange(len(audio), dtype=np.float32)
    xi = np.arange(int(len(audio) * ratio), dtype=np.float32) / ratio
    return np.interp(xi, x, audio).astype("float32")


def _rgb_to_bgr(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb is None:
        return None
    return img_rgb[:, :, ::-1]


def _tts_to_b64(text: str) -> Optional[str]:
    if not text:
        return None
    try:
        buf = io.BytesIO()
        # gTTS requires a filename; write to a temp in-memory by intercepting save
        # Workaround: write to a temporary file-like path using NamedTemporaryFile is more reliable.
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            gTTS(text=text, lang="en", slow=False).save(tmp_path)
            with open(tmp_path, "rb") as f:
                data = f.read()
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:audio/mpeg;base64,{b64}"
    except Exception:
        return None


import threading
_models_lock = threading.Lock()
voice: Optional[Any] = None
face: Optional[Any] = None
fuser: Optional[Any] = None


def _get_components() -> Tuple[Any, Any, EmotionFuser]:
    global voice, face, fuser
    if voice is None or face is None or fuser is None:
        with _models_lock:
            if voice is None:
                from voice_emotion import VoiceEmotionRecognizer  # lazy import
                voice = VoiceEmotionRecognizer()
            if face is None:
                from face_emotion import FaceEmotionDetector  # lazy import
                face = FaceEmotionDetector()
            if fuser is None:
                fuser = EmotionFuser()
    return voice, face, fuser


app = FastAPI(title="Emotional Assistant API", version="1.0.0")

# Open up CORS so Lovable (or localhost frontends) can call us easily.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "status": "ok",
        "message": "Emotional Assistant API is running.",
        "docs": "/docs",
        "endpoints": "GET /health, POST /api/analyze",
    }


@app.post("/api/analyze")
async def analyze(
    audio: UploadFile = File(..., description="WAV audio (mono preferred)"),
    image: UploadFile = File(..., description="Webcam snapshot PNG/JPG"),
    name: str = Form("") ,
    api_key: str = Form(""),
):
    # Validate and parse audio
    if not audio.content_type or "wav" not in audio.content_type:
        raise HTTPException(status_code=400, detail=f"Unsupported audio content_type: {audio.content_type}. Please upload WAV.")
    audio_bytes = await audio.read()
    try:
        audio_np, sr_in = _wav_bytes_to_numpy(audio_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    audio_16k = _resample_to_16k(audio_np, sr_in)

    # Validate and parse image
    img_bytes = await image.read()
    img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image data.")

    # STT
    transcript, backend = transcribe_numpy(audio_16k, sr=SAMPLE_RATE)
    user_text = transcript or "(No speech detected)"

    # Load components lazily to avoid long import-time delay
    v_model, f_model, fu = _get_components()

    # Voice emotion
    vres = v_model.classify(audio_16k, sampling_rate=SAMPLE_RATE)
    emo_voice = vres.as_json()

    # Face emotion
    face_results = f_model.detect(img_bgr)
    if not face_results:
        annotated = img_bgr
        fused_payload = None
        reply_text = "No face detected. Please try again with a clearer image."
        audio_b64 = _tts_to_b64(reply_text)
    else:
        # Fusion
        fused = fu.update(face_results=face_results, voice_result=vres, meta={"frame_shape": img_bgr.shape})
        fused_payload = {"primary": fused.primary, "confidence": float(fused.confidence)}

        # Gemini
        try:
            client = GoogleAIClient(api_key=api_key or None)
            reply_text = client.generate_reply(
                user_text=user_text,
                emotion=fused_payload,
                personalization={"name": name} if name else None,
                context={"stt_backend": backend},
            )
        except Exception as e:
            reply_text = f"[Gemini error] {e}"
        audio_b64 = _tts_to_b64(reply_text)
        # Lazy import draw_results to avoid TF init on startup
        from face_emotion import draw_results  # noqa: WPS433
        annotated = draw_results(img_bgr.copy(), face_results)

    # Encode annotated image as base64 PNG
    ok, png_bytes = cv2.imencode('.png', annotated)
    img_b64 = None
    if ok:
        img_b64 = "data:image/png;base64," + base64.b64encode(png_bytes.tobytes()).decode("ascii")

    payload: Dict[str, Any] = {
        "transcript": user_text,
        "stt_backend": backend,
        "emotions": {
            "voice_emotion": emo_voice,
            "fused_emotion": fused_payload,
        },
        "reply": reply_text,
        "audio_base64": audio_b64,
        "annotated_image_base64": img_b64,
    }
    return JSONResponse(payload)


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server_api:app", host="0.0.0.0", port=port)
