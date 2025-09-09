# My Emotional Assistant AI - Starter Modules

This folder contains two focused Python modules to get you moving fast on Windows (CPU‑only):

- `google_ai_client.py`: A thin wrapper for Google AI Studio (Gemini) API that conditions responses on emotion metadata.
- `voice_emotion.py`: Voice emotion recognition (SER) using WavLM Base+ (SUPERB ER) via Hugging Face Transformers, running on CPU.
- `assistant_runner.py`: Glue script that records audio, classifies emotion, calls Gemini for a response, and speaks it via gTTS.
- `server_api.py`: FastAPI backend exposing `/api/analyze` for Lovable or any web client.
- `voice_chat.py`: Speak → speech-to-text → voice emotion → Gemini → gTTS speech (end-to-end voice chat).
    - Use `--advanced` to enable a stronger model with valence/arousal/dominance.
    - Use `--tts-backend edge` for more natural Microsoft neural voices with emotion styles (default).

## 1) Setup

Install Python 3.9–3.12. Then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install google-generativeai transformers torch torchaudio sounddevice numpy
pip install gTTS playsound
pip install fastapi uvicorn[standard]
pip install SpeechRecognition vosk
pip install edge-tts
```

Set your Google key (PowerShell):

```powershell
$env:GOOGLE_API_KEY = "YOUR_KEY_HERE"
```

You can persist the key by adding it to your user environment variables in Windows.

## 2) Test voice emotion (SER)

```powershell
python voice_emotion.py --seconds 3
# or continuous loop
python voice_emotion.py --seconds 3 --loop
```

Expected output (example):

```
{'primary': 'sad', 'confidence': 0.81, 'topk': [{'label': 'sad', 'score': 0.81}, ...], 'timestamp': 1690000000.0}
```

## 3) Get a Gemini reply conditioned on emotion

```powershell
python - <<'PY'
from google_ai_client import GoogleAIClient
client = GoogleAIClient()
reply = client.generate_reply(
    user_text="I feel overwhelmed with exams.",
    emotion={"primary": "sad", "confidence": 0.82, "valence": -0.5, "arousal": 0.3},
    personalization={"likes": ["lofi"], "name": "Alex"},
)
print(reply)
PY
```

## 4) Wire them together (example)

Record a snippet, classify, then send to Gemini:
## 5) End-to-end runner (SER → Gemini → gTTS)

```powershell
python .\assistant_runner.py --seconds 3
# or continuous mode
python .\assistant_runner.py --seconds 3 --loop --name "Alex"
```


```powershell
python - <<'PY'
from google_ai_client import GoogleAIClient
from voice_emotion import VoiceEmotionRecognizer

ser = VoiceEmotionRecognizer()
emo = ser.classify_from_mic(seconds=3).as_json()
client = GoogleAIClient()
reply = client.generate_reply(
    user_text="Hey, I just wanted to talk.",
    emotion={"primary": emo["primary"], "confidence": emo["confidence"]},
)
print("Emotion:", emo)
print("Reply:\n", reply)
PY
```

## 6) HTTP API for Lovable (FastAPI)

Run the backend server:

```powershell
uvicorn server_api:app --host 0.0.0.0 --port 8000
```

Health check:

```text
GET http://localhost:8000/health -> {"status":"ok"}
```

Analyze (multipart/form-data):

- POST http://localhost:8000/api/analyze
- form fields:
    - audio: WAV file (mono preferred, any sr)
    - image: PNG/JPG frame from webcam
    - name: optional
    - api_key: optional (fallback to env GOOGLE_API_KEY)

Response JSON fields:
- transcript, stt_backend
- emotions: voice_emotion, fused_emotion
- reply
- audio_base64: data:audio/mpeg;base64,... (play directly in a browser)
- annotated_image_base64: data:image/png;base64,...

## 7) Voice chat (speak to Gemini with emotion)

```powershell
python .\voice_chat.py --seconds 3 --loop --name "Alex"
```

Optional offline STT: download a Vosk English model and set `VOSK_MODEL_PATH` to its folder for offline speech recognition.

Advanced emotion (adds valence/arousal/dominance):

```powershell
python .\voice_chat.py --seconds 3 --loop --advanced
```

Natural TTS (Edge voices):

```powershell
python .\voice_chat.py --loop --tts-backend edge --tts-voice "en-US-JennyNeural"
```

Other good voices: en-US-AriaNeural, en-GB-SoniaNeural, en-IN-NeerjaNeural.

## Notes
- CPU‑only friendly: models are small enough for a basic laptop. If you later add a GPU, set device to CUDA.
- For stability in noisy rooms, consider adding a VAD (e.g., Silero VAD) and slightly longer windows (3–4s).
- Future extension: Add a V/A/D model (`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`) once the MVP works.
