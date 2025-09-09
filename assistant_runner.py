"""
Assistant Runner: Voice+Face Emotion Fusion -> Gemini Reply -> gTTS Speech (CPU, Windows-friendly)

Usage examples (PowerShell):
    python assistant_runner.py --seconds 3
    python assistant_runner.py --seconds 3 --loop
    python assistant_runner.py --seconds 3 --use-fusion --name Alex

Requires env var GOOGLE_API_KEY to be set.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from typing import Dict, Optional

from gtts import gTTS
from playsound import playsound

from google_ai_client import GoogleAIClient
from voice_emotion import VoiceEmotionRecognizer
from emotion_fusion import EmotionFuser
from face_emotion import FaceEmotionDetector

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # webcam optional


def speak_text(text: str, lang: str = "en", slow: bool = False) -> None:
    if not text:
        return
    tts = gTTS(text=text, lang=lang, slow=slow)
    # On Windows, NamedTemporaryFile with delete=False to allow playsound to read it.
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
        tmp_path = fp.name
    try:
        tts.save(tmp_path)
        playsound(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def run_once(
    seconds: float = 3.0,
    name: str | None = None,
    use_fusion: bool = False,
    voice: VoiceEmotionRecognizer | None = None,
    fuser: EmotionFuser | None = None,
    face: FaceEmotionDetector | None = None,
    cap: Optional[object] = None,
) -> Dict[str, object]:
    # Record user speech and transcribe
    from stt import transcribe_numpy
    import numpy as np
    import sounddevice as sd
    print("[INFO] Please speak now...")
    frames = int(16000 * seconds)
    audio = sd.rec(frames, samplerate=16000, channels=1, dtype="float32")
    sd.wait()
    audio = audio[:, 0]
    transcript, stt_backend = transcribe_numpy(audio, sr=16000)
    print(f"[USER SAID] {transcript if transcript else '(No speech detected)'}")

    # Voice emotion
    ser = voice or VoiceEmotionRecognizer()
    vres = ser.classify(audio, sampling_rate=16000)
    emo_voice = vres.as_json()

    fused_emotion = None
    face_results = None
    if use_fusion and cv2 is not None and face is not None and fuser is not None:
        frame = None
        if cap is not None:
            ok, frm = cap.read()
            if ok:
                frame = frm
        if frame is not None:
            face_results = face.detect(frame)
            fused = fuser.update(face_results=face_results, voice_result=vres, meta={"frame_shape": frame.shape})
            fused_emotion = {
                "primary": fused.primary,
                "confidence": fused.confidence,
                "dist": fused.dist,
                "details": fused.details,
            }
        else:
            # fallback to voice-only if no frame
            fused_emotion = {"primary": emo_voice["primary"], "confidence": emo_voice["confidence"], "dist": {}, "details": {}}
    else:
        fused_emotion = {"primary": emo_voice["primary"], "confidence": emo_voice["confidence"], "dist": {}, "details": {}}

    # Gemini reply
    try:
        client = GoogleAIClient()
    except Exception as e:
        print("[ERROR] GoogleAIClient init failed:", e)
        print("Hint: Set $env:GOOGLE_API_KEY in PowerShell to your Gemini API key.")
        return {"error": str(e), "emotion": emo_voice}

    personalization = {"name": name} if name else None
    reply = client.generate_reply(
        user_text=transcript or "(No speech detected)",
        emotion={"primary": fused_emotion["primary"], "confidence": fused_emotion["confidence"]},
        personalization=personalization,
    )

    if use_fusion:
        print("Voice:", emo_voice)
        print("Face count:", len(face_results or []))
        print("Fused:", {k: v for k, v in fused_emotion.items() if k != "dist"})
    else:
        print("Emotion:", emo_voice)
    print("Reply:\n", reply)

    # Speak
    speak_text(reply)

    return {"emotion": fused_emotion, "reply": reply, "transcript": transcript}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the emotional assistant pipeline (Voice+Face Fusion -> Gemini -> gTTS)")
    parser.add_argument("--seconds", type=float, default=3.0, help="Seconds to record per SER window")
    parser.add_argument("--loop", action="store_true", help="Run continuously until Ctrl+C")
    parser.add_argument("--name", type=str, default=None, help="Optional user name for personalization")
    parser.add_argument("--use-fusion", action="store_true", help="Fuse face + voice emotions and apply smoothing")
    args = parser.parse_args()

    try:
        # Initialize persistent components
        face = FaceEmotionDetector() if args.use_fusion else None
        fuser = EmotionFuser() if args.use_fusion else None
        voice = VoiceEmotionRecognizer()
        cap = None
        if args.use_fusion and cv2 is not None:
            cap = cv2.VideoCapture(0)
            if (not cap.isOpened()):
                print("[WARN] Webcam not available; continuing with voice-only.")
                cap = None

        # Greeting at startup
        greeting = "Hello, I'm your personal assistant Bay. How are you feeling today? Tell me about today."
        print("[ASSISTANT]", greeting)
        speak_text(greeting)

        def user_wants_to_quit(transcript: str) -> bool:
            if not transcript:
                return False
            quit_words = ["bye", "goodbye", "quit", "exit", "see you", "stop"]
            return any(q in transcript.lower() for q in quit_words)

        if args.loop:
            print("Speak; recording in a loop. Say 'bye' or press Ctrl+C to stop.")
            while True:
                result = run_once(seconds=args.seconds, name=args.name, use_fusion=args.use_fusion, voice=voice, fuser=fuser, face=face, cap=cap)
                transcript = result.get("transcript", "")
                if user_wants_to_quit(transcript):
                    print("[INFO] Detected 'bye' or quit word. Exiting.")
                    break
                # Q-to-quit (optional):
                import msvcrt
                print("Press Q to quit or speak to continue...")
                if msvcrt.kbhit():
                    key = msvcrt.getch()
                    if key in [b'q', b'Q']:
                        print("[INFO] Q pressed. Exiting.")
                        break
                time.sleep(0.2)
        else:
            run_once(seconds=args.seconds, name=args.name, use_fusion=args.use_fusion, voice=voice, fuser=fuser, face=face, cap=cap)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as e:
        print("[FATAL]", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
