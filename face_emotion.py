"""
Facial emotion detection using the free FER library (HSEmotion backend).
- CPU-friendly, no API keys, no manual model downloads.
- API: FaceEmotionDetector.detect(image_bgr) -> list of {bbox, emotion, score, scores}

Emotions (typical): ['angry','disgust','fear','happy','sad','surprise','neutral']
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("opencv-python is required. Install with `pip install opencv-python`.") from e

try:
    from fer import FER  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("fer is required. Install with `pip install fer`." ) from e


class FaceEmotionDetector:
    def __init__(self, mtcnn: bool = False) -> None:
        # mtcnn=True is more robust but may require extra deps; default False for simplicity
        try:
            self._detector = FER(mtcnn=mtcnn)
        except Exception:
            # Fallback to non-mtcnn if creation failed
            self._detector = FER(mtcnn=False)

    def detect(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        # FER handles BGR internally; pass as-is.
        if image_bgr is None or image_bgr.size == 0:
            return []
        preds = self._detector.detect_emotions(image_bgr) or []
        results: List[Dict[str, Any]] = []
        for p in preds:
            box_raw = p.get('box', None)
            if isinstance(box_raw, np.ndarray):
                box_list = box_raw.flatten().tolist()
            elif box_raw is None:
                box_list = [0, 0, 0, 0]
            else:
                box_list = list(box_raw)
            if len(box_list) < 4:
                box_list = (box_list + [0, 0, 0, 0])[:4]
            x, y, w, h = [int(v) for v in box_list[:4]]

            emotions_raw = p.get('emotions', {})
            emotions: Dict[str, float] = emotions_raw if isinstance(emotions_raw, dict) else {}
            if emotions:
                emotion = max(emotions, key=emotions.get)
                try:
                    score = float(emotions[emotion])
                except Exception:
                    score = 0.0
            else:
                emotion, score = 'neutral', 0.0
            results.append({
                'bbox': (x, y, w, h),
                'emotion': emotion,
                'score': score,
                'scores': emotions,
            })
        return results


def draw_results(image_bgr: np.ndarray, results: List[Dict[str, Any]]) -> np.ndarray:
    out = image_bgr.copy()
    for r in results:
        x, y, w, h = r['bbox']
        emotion = r['emotion']
        score = r['score']
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), 2)
        label = f"{emotion} {score:.2f}"
        cv2.putText(out, label, (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    return out
