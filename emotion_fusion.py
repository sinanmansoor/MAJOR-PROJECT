"""
Multimodal emotion fusion with temporal smoothing and hysteresis.
- Combines voice SER and facial emotion probabilities.
- Applies adaptive modality weighting and EMA smoothing.
- Adds hysteresis and dwell time to reduce rapid flips.

APIs
- EmotionFuser.update(face_results, voice_result, meta) -> FusedEmotion
  face_results: list of dicts from face_emotion.FaceEmotionDetector.detect
  voice_result: EmotionResult from voice_emotion.VoiceEmotionRecognizer.classify(...)
  meta: optional dict, e.g., {'frame_shape': (H, W, C)}

Strategy (literature-inspired):
- Late fusion with adaptive weights per modality based on confidence/quality
  (cf. late fusion/common in affective computing; weight by reliability).
- Temporal smoothing using EMA over the class distribution (cf. Kalman/EMA).
- Hysteresis: require margin and/or dwell to switch the discrete label to avoid chattering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import math

import numpy as np

# Canonical label set shared by both modalities
CANON_LABELS: Tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)
LABEL_INDEX = {lbl: i for i, lbl in enumerate(CANON_LABELS)}


def _normalize_dist(d: np.ndarray) -> np.ndarray:
    s = float(np.sum(d))
    return d / s if s > 1e-12 else np.full_like(d, 1.0 / len(d))


def _dict_to_dist(scores: Dict[str, float]) -> np.ndarray:
    vec = np.zeros(len(CANON_LABELS), dtype=np.float32)
    for k, v in scores.items():
        idx = LABEL_INDEX.get(k.lower())
        if idx is not None:
            vec[idx] = float(max(0.0, v))
    return _normalize_dist(vec)


def _topk_to_dist(topk: List[Dict[str, float]]) -> np.ndarray:
    vec = np.zeros(len(CANON_LABELS), dtype=np.float32)
    for item in topk:
        lbl = item.get("label", "").lower()
        score = float(item.get("score", 0.0))
        idx = LABEL_INDEX.get(lbl)
        if idx is not None:
            vec[idx] = max(vec[idx], score)
    return _normalize_dist(vec)


@dataclass
class FusedEmotion:
    primary: str
    confidence: float
    dist: Dict[str, float]
    details: Dict[str, object]
    timestamp: float


class EmotionFuser:
    def __init__(
        self,
        base_w_voice: float = 0.6,
        base_w_face: float = 0.4,
        ema_beta: float = 0.4,
        switch_margin: float = 0.08,
        min_dwell: int = 2,
    ) -> None:
        self.base_w_voice = base_w_voice
        self.base_w_face = base_w_face
        self.ema_beta = ema_beta
        self.switch_margin = switch_margin
        self.min_dwell = min_dwell

        self.prev_dist: Optional[np.ndarray] = None
        self.prev_primary: Optional[str] = None
        self.dwell_count: int = 0

    def reset(self) -> None:
        self.prev_dist = None
        self.prev_primary = None
        self.dwell_count = 0

    def _adaptive_weights(
        self,
        voice_conf: Optional[float],
        face_conf: Optional[float],
        face_area_ratio: Optional[float],
    ) -> Tuple[float, float]:
        wv = self.base_w_voice
        wf = self.base_w_face
        if voice_conf is not None:
            wv *= 0.5 + max(0.0, min(1.0, voice_conf))  # scale 0.5..1.5
        if face_conf is not None:
            wf *= 0.5 + max(0.0, min(1.0, face_conf))
        if face_area_ratio is not None:
            # boost face if face is large and likely frontal; cap effect
            boost = 0.5 + min(1.0, face_area_ratio * 6.0)  # up to ~0.5..1.5
            wf *= boost
        return wv, wf

    def update(
        self,
        face_results: Optional[List[Dict[str, object]]],
        voice_result: Optional[object],  # Expecting EmotionResult-like
        meta: Optional[Dict[str, object]] = None,
    ) -> FusedEmotion:
        # Build distributions
        voice_dist = None
        voice_conf = None
        if voice_result is not None:
            # voice_result should have attributes: topk (list of dicts), confidence (float), primary (str)
            try:
                voice_dist = _topk_to_dist(getattr(voice_result, "topk", []))
                voice_conf = float(getattr(voice_result, "confidence", 0.0))
            except Exception:
                voice_dist = None
                voice_conf = None

        face_dist = None
        face_conf = None
        face_area_ratio = None
        frame_h = frame_w = None
        if meta and isinstance(meta.get("frame_shape"), (list, tuple)):
            frame_h, frame_w = meta["frame_shape"][0], meta["frame_shape"][1]

        if face_results:
            # choose the best face by score
            best = None
            for r in face_results:
                sc = float(r.get("score", 0.0))
                if best is None or sc > float(best.get("score", 0.0)):
                    best = r
            if best is not None:
                face_conf = float(best.get("score", 0.0))
                scores = best.get("scores", {}) or {}
                if isinstance(scores, dict):
                    face_dist = _dict_to_dist({k.lower(): float(v) for k, v in scores.items()})
                # area ratio
                try:
                    x, y, w, h = best.get("bbox", (0, 0, 0, 0))
                    if frame_h and frame_w:
                        face_area_ratio = max(0.0, min(1.0, (w * h) / float(frame_h * frame_w)))
                except Exception:
                    pass

        # If one modality missing, fall back to the other
        if face_dist is None and voice_dist is None:
            # Nothing at all; return neutral with low confidence but preserve state smoothing
            base = np.zeros(len(CANON_LABELS), dtype=np.float32)
            base[LABEL_INDEX["neutral"]] = 1.0
            fused = base
            wv = wf = 0.0
        else:
            wv, wf = self._adaptive_weights(voice_conf, face_conf, face_area_ratio)
            if voice_dist is None:
                fused = face_dist  # type: ignore
            elif face_dist is None:
                fused = voice_dist
            else:
                fused = _normalize_dist(wv * voice_dist + wf * face_dist)

        # EMA smoothing over time
        if self.prev_dist is None:
            smooth = fused
        else:
            beta = self.ema_beta
            smooth = _normalize_dist(beta * fused + (1.0 - beta) * self.prev_dist)
        self.prev_dist = smooth

        # Select primary with hysteresis
        idx_new = int(np.argmax(smooth))
        lbl_new = CANON_LABELS[idx_new]
        prob_new = float(smooth[idx_new])

        if self.prev_primary is None:
            primary = lbl_new
            self.prev_primary = primary
            self.dwell_count = 1
        else:
            idx_prev = LABEL_INDEX[self.prev_primary]
            prob_prev = float(smooth[idx_prev])
            if lbl_new != self.prev_primary:
                # Need margin or dwell to switch
                if (prob_new > prob_prev + self.switch_margin) or (self.dwell_count >= self.min_dwell):
                    primary = lbl_new
                    self.prev_primary = primary
                    self.dwell_count = 1
                else:
                    primary = self.prev_primary
                    self.dwell_count += 1
            else:
                primary = self.prev_primary
                self.dwell_count += 1

        details = {
            "weights": {"voice": wv, "face": wf},
            "voice_conf": voice_conf,
            "face_conf": face_conf,
            "face_area_ratio": face_area_ratio,
            "dist": {lbl: float(smooth[i]) for i, lbl in enumerate(CANON_LABELS)},
        }
        return FusedEmotion(
            primary=primary,
            confidence=prob_new,
            dist=details["dist"],
            details=details,
            timestamp=time.time(),
        )
