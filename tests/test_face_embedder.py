from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cheta.face import embedder


class FakeDetector:
    """Reports one face filling the middle half of whatever image it is given."""

    def __init__(self) -> None:
        self.size = (0, 0)

    def setInputSize(self, size: tuple[int, int]) -> None:
        self.size = size

    def detect(self, image: np.ndarray) -> tuple[int, np.ndarray]:
        h, w = image.shape[:2]
        assert (w, h) == self.size
        row = np.zeros((1, 15), dtype=np.float32)
        row[0, :4] = w / 4, h / 4, w / 2, h / 2
        row[0, 14] = 0.87
        return 1, row


class FakeRecognizer:
    def alignCrop(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        self.frame_shape, self.box = frame.shape, face[:4].tolist()
        return frame

    def feature(self, aligned: np.ndarray) -> np.ndarray:
        return np.ones((1, 128), dtype=np.float32)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    made: dict[str, Any] = {"detector": FakeDetector(), "recognizer": FakeRecognizer()}

    def create_detector(*args: Any, **kwargs: Any) -> FakeDetector:
        made["score_threshold"] = kwargs.get("score_threshold")
        return made["detector"]

    monkeypatch.setattr(cv2.FaceDetectorYN, "create", create_detector)
    monkeypatch.setattr(cv2.FaceRecognizerSF, "create", lambda *a, **k: made["recognizer"])
    return made


def test_detects_small_but_recognises_at_full_resolution(fakes: dict[str, Any]) -> None:
    face = embedder.SFaceEmbedder(Path("yunet"), Path("sface"))

    obs = face.observe(np.zeros((720, 1280, 3), dtype=np.uint8))

    assert fakes["detector"].size == (640, 360)
    assert fakes["recognizer"].frame_shape == (720, 1280, 3)
    assert fakes["recognizer"].box == [320, 180, 640, 360]
    assert obs is not None and obs.center == (640, 360)


def test_detector_uses_our_score_cutoff_not_opencvs(fakes: dict[str, Any]) -> None:
    embedder.SFaceEmbedder(Path("yunet"), Path("sface"))

    assert fakes["score_threshold"] == embedder.MIN_DETECTION_SCORE
