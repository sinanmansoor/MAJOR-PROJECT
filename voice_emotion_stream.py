"""
Advanced Voice Emotion Recognition (CPU) with optional VAD + smoothing.

- Uses WavLM Base+ ER for categorical emotion.
- Optional Silero VAD to skip silent/noise-only windows.
- Smoothing across recent windows to reduce jitter.

Install (PowerShell):
    pip install transformers torch torchaudio sounddevice numpy
    # optional, first use downloads the VAD model
    # (Already covered by torch; torch.hub will download weights.)

Run:
    python voice_emotion_stream.py --seconds 3 --loop --use-vad
    python voice_emotion_stream.py --list-devices

Outputs JSON like:
    {"primary": "sad", "confidence": 0.82, "topk": [...], "timestamp": 1690000000.0}
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import sounddevice as sd
import torch
from transformers import pipeline

MODEL_NAME = "superb/wavlm-base-plus-superb-er"
SAMPLE_RATE = 16000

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


class SileroVADWrapper:
    def __init__(self, sampling_rate: int = SAMPLE_RATE, threshold: float = 0.5):
        self.sampling_rate = sampling_rate
        self.threshold = threshold
        self.model = None
        self.get_speech_timestamps = None
        self._load()

    def _load(self) -> None:
        # Lazy download on first use; cached afterwards
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
        )
        (get_speech_timestamps, _, _, _, _) = utils
        self.model = model
        self.get_speech_timestamps = get_speech_timestamps

    def is_voiced(self, audio: np.ndarray) -> bool:
        if self.model is None or self.get_speech_timestamps is None:
            return True
        wav = torch.from_numpy(audio).float()
        if wav.ndim > 1:
            wav = wav.mean(dim=-1)
        speech_ts = self.get_speech_timestamps(wav, self.model, sampling_rate=self.sampling_rate)
        return len(speech_ts) > 0


class VoiceEmotionStream:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cpu",
        top_k: int = 5,
        use_vad: bool = False,
        smooth_k: int = 5,
        ema_alpha: float = 0.6,
    ) -> None:
        self.classifier = pipeline(
            task="audio-classification",
            model=model_name,
            device=0 if (device == "cuda" and torch.cuda.is_available()) else -1,
            top_k=top_k,
        )
        self.top_k = top_k
        self.vad = SileroVADWrapper() if use_vad else None
        self.last_primary: Optional[str] = None
        self.last_score: float = 0.0
        self.ema_alpha = ema_alpha
        self.recent: Deque[str] = deque(maxlen=max(1, smooth_k))

    @staticmethod
    def _normalize_scores(outputs: List[Dict[str, float]]) -> List[Dict[str, float]]:
        normalized = []
        for o in outputs:
            lbl = LABEL_ALIAS.get(o["label"].lower(), o["label"].lower())
            normalized.append({"label": lbl, "score": float(o["score"])})
        return normalized

    def classify_window(self, audio: np.ndarray, sampling_rate: int = SAMPLE_RATE) -> EmotionResult:
        outputs: List[Dict[str, float]] = self.classifier({"array": audio, "sampling_rate": sampling_rate})
        normalized = self._normalize_scores(outputs)
        best = max(normalized, key=lambda d: d["score"]) if normalized else {"label": "neutral", "score": 0.0}

        primary = best["label"]
        conf = best["score"]
        # EMA smoothing when not switching labels
        if self.last_primary == primary:
            conf = self.ema_alpha * conf + (1 - self.ema_alpha) * self.last_score
        else:
            # Resist switching on weak evidence
            if self.last_primary and conf < 0.55 and self.last_score > conf:
                primary = self.last_primary
                conf = 0.95 * self.last_score

        self.last_primary, self.last_score = primary, conf
        self.recent.append(primary)

        # Majority vote on recent labels
        if len(self.recent) > 1:
            counts = Counter(self.recent)
            primary = max(counts.items(), key=lambda kv: kv[1])[0]
        return EmotionResult(primary=primary, confidence=conf, topk=normalized[: self.top_k], timestamp=time.time())

    def analyze_once(self, seconds: float = 3.0, device_index: Optional[int] = None, skip_unvoiced: bool = False) -> Optional[EmotionResult]:
        frames = int(SAMPLE_RATE * seconds)
        audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device_index)
        sd.wait()
        audio = audio[:, 0]

        if self.vad is not None:
            if not self.vad.is_voiced(audio):
                if skip_unvoiced:
                    return None
                # Treat unvoiced as neutral with low confidence
                return EmotionResult(primary="neutral", confidence=0.2, topk=[{"label": "neutral", "score": 0.2}], timestamp=time.time())

        return self.classify_window(audio, sampling_rate=SAMPLE_RATE)


def list_devices() -> List[Tuple[int, str]]:
    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        name = dev.get("name", f"Device {idx}")
        max_input = dev.get("max_input_channels", 0)
        if max_input and max_input > 0:
            devices.append((idx, name))
    return devices


def main() -> int:
    parser = argparse.ArgumentParser(description="Advanced Voice Emotion Recognition with optional VAD and smoothing")
    parser.add_argument("--seconds", type=float, default=3.0, help="Seconds per analysis window")
    parser.add_argument("--loop", action="store_true", help="Run continuously until Ctrl+C")
    parser.add_argument("--use-vad", action="store_true", help="Use Silero VAD to skip silent/noise-only windows")
    parser.add_argument("--skip-unvoiced", action="store_true", help="Skip printing when no voice is detected")
    parser.add_argument("--device", type=int, default=None, help="Input device index (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true", help="List microphone devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        for idx, name in list_devices():
            print(f"{idx}: {name}")
        return 0

    stream = VoiceEmotionStream(use_vad=args.use_vad)

    try:
        if args.loop:
            print("Running in a loop. Press Ctrl+C to stop.")
            while True:
                res = stream.analyze_once(seconds=args.seconds, device_index=args.device, skip_unvoiced=args.skip_unvoiced)
                if res is not None:
                    print(res.as_json())
        else:
            res = stream.analyze_once(seconds=args.seconds, device_index=args.device, skip_unvoiced=args.skip_unvoiced)
            if res is not None:
                print(res.as_json())
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as e:
        print("[FATAL]", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
