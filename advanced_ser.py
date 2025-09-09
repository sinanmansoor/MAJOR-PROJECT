"""
Advanced Speech Emotion Recognition (SER): categorical + dimensional (V/A/D).

- Categorical: WavLM Base+ (SUPERB ER) for primary emotion on CPU.
- Dimensional: audEERING wav2vec2-large-robust MSP (valence/arousal/dominance) for nuance.

Returns a fused result that keeps your original primary label but augments with V/A/D for better conditioning.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    AutoProcessor,
    pipeline,
)

# Models
CAT_MODEL = "superb/wavlm-base-plus-superb-er"
DIM_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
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
class SEROutput:
    primary: str
    confidence: float
    topk: List[Dict[str, float]]
    valence: Optional[float]
    arousal: Optional[float]
    dominance: Optional[float]
    timestamp: float

    def as_json(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "primary": self.primary,
            "confidence": float(self.confidence),
            "topk": [{"label": t["label"], "score": float(t["score"])} for t in self.topk],
            "timestamp": self.timestamp,
        }
        if self.valence is not None:
            d["valence"] = float(self.valence)
        if self.arousal is not None:
            d["arousal"] = float(self.arousal)
        if self.dominance is not None:
            d["dominance"] = float(self.dominance)
        return d


class AdvancedEmotionRecognizer:
    def __init__(self, device: str = "cpu", top_k: int = 5) -> None:
        # Categorical pipeline
        self.cat = pipeline(
            task="audio-classification",
            model=CAT_MODEL,
            device=0 if (device == "cuda" and torch.cuda.is_available()) else -1,
            top_k=top_k,
        )
        self.top_k = top_k
        # Dimensional model (manual forward for regression-like output)
        self.dim_config = AutoConfig.from_pretrained(DIM_MODEL)
        # Prefer AutoProcessor if available; otherwise feature extractor
        try:
            self.dim_processor = AutoProcessor.from_pretrained(DIM_MODEL)
        except Exception:
            self.dim_processor = AutoFeatureExtractor.from_pretrained(DIM_MODEL)
        self.dim_model = AutoModelForAudioClassification.from_pretrained(DIM_MODEL)
        self.dim_model.eval()
        self.prev_primary: Optional[str] = None
        self.prev_score: float = 0.0
        self.alpha = 0.6  # EMA smoothing for confidence

    @staticmethod
    def _normalize_cat(outputs: List[Dict[str, float]]) -> List[Dict[str, float]]:
        normalized: List[Dict[str, float]] = []
        for o in outputs:
            lbl = LABEL_ALIAS.get(o["label"].lower(), o["label"].lower())
            normalized.append({"label": lbl, "score": float(o["score"])})
        return normalized

    def _categorical(self, audio: np.ndarray) -> (str, float, List[Dict[str, float]]):
        outs: List[Dict[str, float]] = self.cat({"array": audio, "sampling_rate": SAMPLE_RATE})
        norm = self._normalize_cat(outs)
        best = max(norm, key=lambda d: d["score"]) if norm else {"label": "neutral", "score": 0.0}
        primary = best["label"]
        conf = best["score"]
        # temporal smoothing on primary confidence
        if self.prev_primary == primary:
            conf = self.alpha * conf + (1 - self.alpha) * self.prev_score
        else:
            if self.prev_primary and conf < 0.55 and self.prev_score > conf:
                primary = self.prev_primary
                conf = 0.95 * self.prev_score
        self.prev_primary, self.prev_score = primary, conf
        return primary, conf, norm[: self.top_k]

    @torch.no_grad()
    def _dimensional(self, audio: np.ndarray) -> Dict[str, float]:
        # Prepare inputs
        inputs = self.dim_processor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
        )
        out = self.dim_model(**inputs)
        logits = out.logits.squeeze(0)  # (3,) expected
        # Map logits to [-1, 1] using tanh as a safe default
        values = torch.tanh(logits).cpu().numpy().tolist()
        id2label = getattr(self.dim_config, "id2label", {0: "valence", 1: "arousal", 2: "dominance"})
        dim = {id2label.get(i, f"dim_{i}"): float(values[i]) for i in range(len(values))}
        # Ensure canonical keys exist
        dim.setdefault("valence", None)
        dim.setdefault("arousal", None)
        dim.setdefault("dominance", None)
        return dim

    def analyze(self, audio: np.ndarray) -> SEROutput:
        primary, confidence, topk = self._categorical(audio)
        dim = {}
        try:
            dim = self._dimensional(audio)
        except Exception:
            # if dimensional fails, keep None values
            dim = {"valence": None, "arousal": None, "dominance": None}
        return SEROutput(
            primary=primary,
            confidence=confidence,
            topk=topk,
            valence=dim.get("valence"),
            arousal=dim.get("arousal"),
            dominance=dim.get("dominance"),
            timestamp=time.time(),
        )
