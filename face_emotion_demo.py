"""
Webcam demo for facial emotion detection.
- Press Q to quit.
- Shows per-face top emotion with confidence.

Requires: opencv-python, fer
"""
from __future__ import annotations

import time

import cv2

from face_emotion import FaceEmotionDetector, draw_results


def main() -> None:
    det = FaceEmotionDetector()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (device 0). Try another index, e.g., 1.")

    fps_avg = 0.0
    alpha = 0.1
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        t0 = time.time()
        results = det.detect(frame)
        vis = draw_results(frame, results)
        t1 = time.time()
        fps = 1.0 / max(1e-6, (t1 - t0))
        fps_avg = (1 - alpha) * fps_avg + alpha * fps
        cv2.putText(vis, f"FPS: {fps_avg:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 50), 2)
        cv2.imshow("Facial Emotion", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
