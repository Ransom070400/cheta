"""Face detection (YuNet) and embedding (SFace) via OpenCV. Raw frames are never stored."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from cheta.models import download_model

Frame = NDArray[np.uint8]
MIN_DETECTION_SCORE = 0.85
MIN_FACE_SIZE = 80  # pixels, shortest side of the detected box
MAX_FACES = 4  # recognising each face costs time; the nearest ones matter
MAX_DETECT_SIDE = 640  # detection cost grows with pixels; a Pi needs 0.5 s for a 1280x720 frame


@dataclass(frozen=True)
class FaceObservation:
    """What one frame shows: the face embedding and a head-turn (yaw) proxy.

    ``yaw`` is the nose's horizontal offset from the face centre in units of eye distance:
    about 0 facing the camera, growing in magnitude as the head turns.
    """

    embedding: NDArray[np.float32]
    yaw: float
    center: tuple[float, float] | None = None  # face centre in frame pixels (u right, v down)


class FaceEmbedder(Protocol):
    """Looks at one frame containing a single face."""

    def observe(self, frame: Frame) -> FaceObservation | None:
        """Return the observation, or None when there is not exactly one usable face."""
        ...


def head_yaw(face: NDArray[np.float32]) -> float:
    """Yaw proxy from a YuNet detection row (landmarks: eyes, nose, mouth corners).

    A real head turning moves the nose (which sits in front of the eye plane) sideways relative
    to the eyes and mouth. A flat photo, even tilted or moved, keeps this ratio almost constant.
    """
    r_eye, l_eye, nose, r_mouth, l_mouth = (face[4 + 2 * i : 6 + 2 * i] for i in range(5))
    eye_dist = float(abs(l_eye[0] - r_eye[0]))
    if eye_dist < 1e-6:
        return 0.0
    centre_x = (float(r_eye[0] + l_eye[0]) / 2 + float(r_mouth[0] + l_mouth[0]) / 2) / 2
    return (float(nose[0]) - centre_x) / eye_dist


def cosine_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """Cosine similarity of two vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


class SFaceEmbedder:
    """YuNet detector + SFace recognizer."""

    def __init__(self, yunet_path: str | Path | None = None, sface_path: str | Path | None = None):
        self._yunet_path = str(yunet_path or download_model("yunet"))
        self._sface_path = str(sface_path or download_model("sface"))
        self._detector = cv2.FaceDetectorYN.create(
            self._yunet_path, "", (320, 320), score_threshold=MIN_DETECTION_SCORE
        )
        self._recognizer = cv2.FaceRecognizerSF.create(self._sface_path, "")

    def observe(self, frame: Frame) -> FaceObservation | None:
        seen = self._detect(frame)
        return self._describe(frame, seen[0]) if len(seen) == 1 else None

    def observe_all(self, frame: Frame) -> list[FaceObservation]:
        """Return the faces in view, nearest (largest) first."""
        described = (self._describe(frame, face) for face in self._detect(frame)[:MAX_FACES])
        return [obs for obs in described if obs is not None]

    def _detect(self, frame: Frame) -> list[NDArray[np.float32]]:
        """Usable detection rows in full-frame pixels, largest face first."""
        h, w = frame.shape[:2]
        scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
        small = frame
        if scale < 1.0:
            size = (round(w * scale), round(h * scale))
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            small = np.asarray(resized, dtype=np.uint8)
        self._detector.setInputSize((small.shape[1], small.shape[0]))
        _, detected = self._detector.detect(small)
        if detected is None:
            return []
        rows = np.asarray(detected, dtype=np.float32)
        rows[:, :14] /= scale  # box and landmarks in full-frame pixels; column 14 is the score
        faces: list[NDArray[np.float32]] = list(rows)
        good = [
            f for f in faces if f[14] >= MIN_DETECTION_SCORE and min(f[2], f[3]) >= MIN_FACE_SIZE
        ]
        return sorted(good, key=lambda f: float(f[2] * f[3]), reverse=True)

    def _describe(self, frame: Frame, face: NDArray[np.float32]) -> FaceObservation | None:
        aligned = self._recognizer.alignCrop(frame, face)
        feat = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if not norm:
            return None
        x, y, bw, bh = (float(v) for v in face[:4])
        return FaceObservation(
            embedding=feat / norm, yaw=head_yaw(face), center=(x + bw / 2, y + bh / 2)
        )

    def embed(self, frame: Frame) -> NDArray[np.float32] | None:
        """Embedding only (no yaw)."""
        obs = self.observe(frame)
        return obs.embedding if obs else None
