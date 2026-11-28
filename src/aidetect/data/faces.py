"""Face detection and cropping for video frames (used for DFDC).

Default detector: OpenCV's YuNet (a small CNN from the OpenCV model zoo,
``models/face_detection_yunet_2023mar.onnx``, fetched by scripts/download_data.py).
If the model file is missing, OpenCV's bundled Haar cascade is used instead; it
is faster but returns more false positives (patterns, posters, walls).

The most confident (YuNet) or largest (Haar) face is kept, expanded by a margin
to a square, then resized.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
# <project root>/models/, independent of the working directory
DEFAULT_YUNET_PATH = Path(__file__).resolve().parents[3] / "models" / "face_detection_yunet_2023mar.onnx"


def download_yunet(path: Path = DEFAULT_YUNET_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, path)
    return path


class FaceCropper:
    def __init__(self, margin: float = 1.3, out_size: int = 224, detect_width: int = 640,
                 yunet_model: str | Path | None = DEFAULT_YUNET_PATH, min_score: float = 0.8):
        self.margin = margin
        self.out_size = out_size
        self.detect_width = detect_width
        self.yunet = None
        if yunet_model is not None and Path(yunet_model).exists():
            self.yunet = cv2.FaceDetectorYN.create(str(yunet_model), "", (320, 320), score_threshold=min_score)
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade_path)
            if self.haar.empty():
                raise RuntimeError(f"Could not load face cascade from {cascade_path}")

    @property
    def method(self) -> str:
        return "yunet" if self.yunet is not None else "haar"

    def detect(self, frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        """Return one face box (x, y, w, h) in full-frame pixels, or None."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.detect_width / w)
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1 else frame_bgr

        if self.yunet is not None:
            self.yunet.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.yunet.detect(small)
            if faces is None or len(faces) == 0:
                return None
            x, y, fw, fh = max(faces, key=lambda f: f[-1])[:4]  # last column = confidence
        else:
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            min_side = max(24, int(0.05 * small.shape[1]))
            faces = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
            if len(faces) == 0:
                return None
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        return int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)

    def crop(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Return an RGB square face crop of ``out_size``, or None if no face is found."""
        box = self.detect(frame_bgr)
        if box is None:
            return None
        x, y, fw, fh = box
        cx, cy = x + fw / 2, y + fh / 2
        side = max(fw, fh) * self.margin
        h, w = frame_bgr.shape[:2]
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        face = frame_bgr[y0:y1, x0:x1]
        if face.size == 0:
            return None
        face = cv2.resize(face, (self.out_size, self.out_size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
