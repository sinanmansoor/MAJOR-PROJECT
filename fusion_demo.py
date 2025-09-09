"""
Demo for multimodal emotion fusion: webcam + microphone snapshot.
- Press Q to quit. Press Space to trigger a fusion step.
- Shows current fused emotion and weights.

This is a lightweight harness useful for tuning thresholds.
"""
from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from face_emotion import FaceEmotionDetector, draw_results
from voice_emotion import VoiceEmotionRecognizer
from emotion_fusion import EmotionFuser


def main() -> None:
    face = FaceEmotionDetector()
    voice = VoiceEmotionRecognizer()
    fuser = EmotionFuser()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (device 0)")

    last_text = "Press Space to fuse | Q to quit"
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        faces = face.detect(frame)
        vis = draw_results(frame, faces)

        # Overlay last fused text
        cv2.putText(vis, last_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 50), 2)
        cv2.imshow("Fusion Demo", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        if key == 32:  # Space: capture voice and fuse
            # quick 2s voice capture
            vres = voice.classify_from_mic(seconds=2.0)
            fused = fuser.update(
                face_results=faces,
                voice_result=vres,
                meta={"frame_shape": frame.shape},
            )
            last_text = f"Fused: {fused.primary} ({fused.confidence:.2f})  wV={fused.details['weights']['voice']:.2f} wF={fused.details['weights']['face']:.2f}"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
