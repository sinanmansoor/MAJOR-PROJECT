"""
Voice Emotion Recognition (SER) on CPU using WavLM Base+ (SUPERB ER).

- Records short audio snippets from the default microphone.
- Classifies emotion categories with a Transformers pipeline.
- Optional smoothing to stabilize predictions.

Install:
    pip install transformers torch torchaudio sounddevice numpy

Optional extras for better UX:
    pip install onnxruntime silero vad (if you later add VAD/ONNX)

Usage (script):
    python voice_emotion.py --seconds 3 --loop

Usage (library):
    from voice_emotion import VoiceEmotionRecognizer
    ser = VoiceEmotionRecognizer()
    emotion = ser.classify_from_mic(seconds=3)
    print(emotion)
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import sounddevice as sd
import torch
from transformers import pipeline

# Use a public SER model to avoid gated/removed repo issues
MODEL_NAME = "superb/hubert-large-superb-er"
SAMPLE_RATE = 16000

# Map model labels to a compact set if desired.
# The WavLM ER model usually yields labels like: 'angry', 'happy', 'sad', 'neutral', 'fear', 'disgust', 'surprise'
LABEL_ALIAS = {
    "anger": "angry",
    "angry": "angry",
    "happiness": "happy",
    "happy": "happy",
    "sadness": "sad",
    "sad": "sad",
    "neutral": "neutral",
    "fear": "fear",
    "disgust": "disgust",
    "surprise": "surprise",
}


@dataclass
class EmotionResult:
    primary: str
    confidence: float
    topk: List[Dict[str, float]]
    timestamp: float

    def as_json(self) -> Dict[str, object]:
        return {
            "primary": self.primary,
            "confidence": round(float(self.confidence), 4),
            "topk": [{"label": d["label"], "score": round(float(d["score"]), 4)} for d in self.topk],
            "timestamp": self.timestamp,
        }


class VoiceEmotionRecognizer:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu", top_k: int = 5):
        self.classifier = pipeline(
            task="audio-classification",
            model=model_name,
            device=0 if (device == "cuda" and torch.cuda.is_available()) else -1,
            top_k=top_k,
        )
        self.top_k = top_k
        self.prev_primary: Optional[str] = None
        self.prev_score: float = 0.0
        self.alpha = 0.6  # EMA smoothing factor for confidence

    def record(self, seconds: float = 3.0) -> np.ndarray:
        """Record mono audio from default mic at 16kHz."""
        frames = int(SAMPLE_RATE * seconds)
        audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        return audio[:, 0]

    def classify(self, audio: np.ndarray, sampling_rate: int = SAMPLE_RATE) -> EmotionResult:
        outputs: List[Dict[str, float]] = self.classifier({"array": audio, "sampling_rate": sampling_rate})
        # Normalize labels and pick top-1
        normalized = []
        for o in outputs:
            lbl = LABEL_ALIAS.get(o["label"].lower(), o["label"].lower())
            normalized.append({"label": lbl, "score": float(o["score"])})
        # choose top1
        best = max(normalized, key=lambda d: d["score"]) if normalized else {"label": "neutral", "score": 0.0}

        # Simple temporal smoothing: if label unchanged, EMA the score; if changed but not confident, resist switch.
        primary = best["label"]
        conf = best["score"]
        if self.prev_primary == primary:
            conf = self.alpha * conf + (1 - self.alpha) * self.prev_score
        else:
            # require a small margin to switch emotions to avoid chattering
            if self.prev_primary and conf < 0.55 and self.prev_score > conf:
                primary = self.prev_primary
                conf = 0.95 * self.prev_score

        self.prev_primary, self.prev_score = primary, conf
        return EmotionResult(primary=primary, confidence=conf, topk=normalized[: self.top_k], timestamp=time.time())

    def classify_from_mic(self, seconds: float = 3.0) -> EmotionResult:
        audio = self.record(seconds=seconds)
        return self.classify(audio, sampling_rate=SAMPLE_RATE)


def main():
    parser = argparse.ArgumentParser(description="Voice Emotion Recognition with WavLM Base+ (CPU)")
    parser.add_argument("--seconds", type=float, default=3.0, help="Seconds to record per inference window")
    parser.add_argument("--loop", action="store_true", help="Run in a loop until Ctrl+C")
    args = parser.parse_args()

    recognizer = VoiceEmotionRecognizer()

    try:
        if args.loop:
            print("Recording in a loop. Press Ctrl+C to stop.")
            while True:
                res = recognizer.classify_from_mic(seconds=args.seconds)
                print(res.as_json())
        else:
            res = recognizer.classify_from_mic(seconds=args.seconds)
            print(res.as_json())
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
