"""
Speech-to-Text helpers.

- Prefers offline Vosk if a model is available (set VOSK_MODEL_PATH to the directory).
- Falls back to SpeechRecognition's Google Web Speech API if Vosk isn't available.
- Records with sounddevice at 16 kHz to avoid pyaudio dependency.

Usage:
    from stt import transcribe_numpy
    text, backend = transcribe_numpy(audio, 16000)
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

_SR = 16000


def _try_vosk_load():
    try:
        import vosk  # type: ignore
    except Exception:
        return None, None

    model_path = os.getenv("VOSK_MODEL_PATH")
    if not model_path or not os.path.isdir(model_path):
        return vosk, None

    try:
        model = vosk.Model(model_path)
        return vosk, model
    except Exception:
        return vosk, None


def _transcribe_vosk(audio: np.ndarray, sr: int, vosk_mod, vosk_model) -> Optional[str]:
    if vosk_mod is None or vosk_model is None:
        return None
    # Ensure mono float32
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != _SR:
        # naive resample if needed (shouldn't happen since we record at 16kHz)
        import numpy as _np
        factor = _SR / sr
        x = _np.arange(0, len(audio))
        xi = _np.arange(0, len(audio) * factor) / factor
        audio = _np.interp(xi, x, audio).astype("float32")
        sr = _SR

    # Convert to 16-bit PCM bytes for Vosk
    pcm16 = (audio * 32767.0).clip(-32768, 32767).astype("int16").tobytes()
    rec = vosk_mod.KaldiRecognizer(vosk_model, sr)
    rec.AcceptWaveform(pcm16)
    import json as _json

    try:
        res = _json.loads(rec.Result())
        text = (res.get("text") or "").strip()
        return text if text else None
    except Exception:
        return None


def _transcribe_sr(audio: np.ndarray, sr: int) -> Optional[str]:
    try:
        import speech_recognition as sr_mod  # type: ignore
    except Exception:
        return None

    # Convert float32 mono [-1,1] to 16-bit PCM
    if audio.ndim > 1:
        audio = audio[:, 0]
    pcm16 = (audio * 32767.0).clip(-32768, 32767).astype("int16")
    raw_bytes = pcm16.tobytes()

    recognizer = sr_mod.Recognizer()
    audio_data = sr_mod.AudioData(raw_bytes, sample_rate=sr, sample_width=2)
    try:
        text = recognizer.recognize_google(audio_data)
        return text.strip() if text else None
    except Exception:
        return None


def transcribe_numpy(audio: np.ndarray, sr: int = _SR) -> Tuple[Optional[str], str]:
    """Transcribe numpy audio at 16kHz mono.

    Returns (text or None, backend): backend is 'vosk'|'google'|'none'.
    """
    vosk_mod, vosk_model = _try_vosk_load()
    text = _transcribe_vosk(audio, sr, vosk_mod, vosk_model) if vosk_model is not None else None
    if text:
        return text, "vosk"

    text = _transcribe_sr(audio, sr)
    if text:
        return text, "google"

    return None, "none"
